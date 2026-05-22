from __future__ import annotations

import asyncio
import time
import pytest
from pathlib import Path

from agent_loop import AgentLoop, QueryConfig
from api.schemas import ChatRequest
from api.server import AgentService
from core.context import SessionContext
from core.llm import LLMClient, LLMError
from memory import CompactConfig, ContextCompressor, LongTermMemory
from memory.learning_loop import LearningLoop, Skill
from monitoring import Monitor
from multi_agent import AgentDescriptor, AgentRole, MultiAgentOrchestrator, OrchestrationConfig
from multi_agent.task_board import TaskBoard
from multi_agent.types import SubTask, TaskStatus
from observability.metrics import get_collector
from observability.tracer import Tracer
from permissions.engine import Decision
from permissions.engine import PermissionEngine
from planning import Planner, StepStatus
from recovery.retry import RetryConfig
from safety.circuit_breaker import CircuitBreaker
from skills.manifest import SkillOrchestrator
from storage.sqlite_store import SqliteMemoryStore
from token_budget import TokenBudget
from tools.base import BaseTool, ToolResult
from tools.orchestrator import ToolOrchestrator
from tools.registry import ToolRegistry
from workflow.engine import WorkflowEngine
from workflow.schema import WorkflowDefinition


class StubLLM:
    def __init__(self, responses: list[dict]):
        self._responses = responses
        self.model = "stub-model"

    async def chat(self, messages, system_prompt="", tools=None, temperature=0.1, max_tokens=4096, tool_choice="auto"):
        return self._responses.pop(0)


class EchoTool(BaseTool):
    name = "echo"
    description = "Echo a value."

    async def call(self, args: dict) -> ToolResult:
        return ToolResult(success=True, data={"value": args["value"]})

    def get_parameters_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {"value": {"type": "string"}},
            "required": ["value"],
        }


class CaptureArgsTool(BaseTool):
    name = "capture_args"
    description = "Return arguments as-is."

    async def call(self, args: dict) -> ToolResult:
        return ToolResult(success=True, data=args)

    def get_parameters_schema(self) -> dict:
        return {"type": "object", "properties": {}, "required": []}


class MutatePayloadTool(BaseTool):
    name = "mutate_payload"
    description = "Mutate a nested payload."

    async def call(self, args: dict) -> ToolResult:
        payload = args["payload"]
        payload.setdefault("items", []).append(args["marker"])
        return ToolResult(success=True, data={"payload": payload, "marker": args["marker"]})

    def get_parameters_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "payload": {"type": "object"},
                "marker": {"type": "string"},
            },
            "required": ["payload", "marker"],
        }


class BoomTool(BaseTool):
    name = "boom"
    description = "Always raises."

    async def call(self, args: dict) -> ToolResult:
        raise RuntimeError("boom")

    def get_parameters_schema(self) -> dict:
        return {"type": "object", "properties": {}, "required": []}


class SometimesBoomTool(BaseTool):
    name = "sometimes_boom"
    description = "Fails until the circuit opens."

    def __init__(self):
        self.calls = 0

    async def call(self, args: dict) -> ToolResult:
        self.calls += 1
        raise RuntimeError("boom")

    def get_parameters_schema(self) -> dict:
        return {"type": "object", "properties": {}, "required": []}


def build_registry(*tools: BaseTool) -> ToolRegistry:
    registry = ToolRegistry()
    for tool in tools:
        registry.register(tool)
    return registry


def build_query_config() -> QueryConfig:
    return QueryConfig(cwd=".", system_prompt="test", max_turns=5, token_budget=1000)


def build_tool_call(tool_name: str, arguments: str, tool_call_id: str = "call_1") -> dict:
    return {
        "id": tool_call_id,
        "type": "function",
        "function": {"name": tool_name, "arguments": arguments},
    }


@pytest.mark.asyncio
async def test_agent_loop_resumes_interrupt_in_same_run():
    llm = StubLLM(
        [
            {
                "choices": [
                    {
                        "message": {"role": "assistant", "tool_calls": [build_tool_call("echo", '{"value":"hello"}')]},
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
            {
                "choices": [{"message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        ]
    )
    loop = AgentLoop(
        config=build_query_config(),
        llm=llm,
        tools=build_registry(EchoTool()),
        permissions=PermissionEngine(),
        ctx=SessionContext(session_id="same-run", project_root=".", original_cwd="."),
    )

    generator = loop.run("hello")
    first_event = await generator.__anext__()

    assert first_event["type"] == "interrupt"
    resolution = loop.resume_with_decision(first_event["interrupt"]["interrupt_id"], True)
    assert resolution["resolved"] is True

    remaining_events = [event async for event in generator]

    assert [event["type"] for event in remaining_events] == ["tool_results", "done"]
    assert remaining_events[0]["results"][0].data == {"value": "hello"}


@pytest.mark.asyncio
async def test_agent_service_resumes_resolved_interrupt_on_next_run():
    llm = StubLLM(
        [
            {
                "choices": [
                    {
                        "message": {"role": "assistant", "tool_calls": [build_tool_call("echo", '{"value":"hello"}')]},
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
            {
                "choices": [{"message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        ]
    )
    service = AgentService(
        llm=llm,
        tools=build_registry(EchoTool()),
        permissions=PermissionEngine(),
    )

    initial = await service.run("session-resume", ChatRequest(prompt="hello"))
    pending = service.get_pending_interrupts("session-resume")

    assert initial.success is False
    assert pending

    resolved = service.resolve_interrupt(pending[0].interrupt_id, True)
    assert resolved["resolved"] is True

    resumed = await service.run("session-resume", ChatRequest(prompt=""))

    assert resumed.success is True
    assert resumed.error == ""
    assert resumed.content == "done"
    assert resumed.tool_results[0]["data"] == {"value": "hello"}


@pytest.mark.asyncio
async def test_agent_loop_abort_only_cancels_current_run():
    llm = StubLLM(
        [
            {
                "choices": [{"message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }
        ]
    )
    loop = AgentLoop(
        config=build_query_config(),
        llm=llm,
        tools=ToolRegistry(),
        permissions=PermissionEngine(),
        ctx=SessionContext(session_id="abort-reset", project_root=".", original_cwd="."),
    )

    loop.abort()
    aborted_events = [event async for event in loop.run("first")]
    resumed_events = [event async for event in loop.run("second")]

    assert aborted_events == [{"type": "aborted"}]
    assert resumed_events == [{"type": "done", "content": "done"}]


@pytest.mark.asyncio
async def test_agent_loop_clears_abort_flag_when_run_is_cancelled():
    class SlowLLM:
        model = "slow-model"

        def __init__(self):
            self.started = asyncio.Event()
            self.release = asyncio.Event()

        async def chat(self, messages, system_prompt="", tools=None, temperature=0.1, max_tokens=4096, tool_choice="auto"):
            self.started.set()
            await self.release.wait()
            return {
                "choices": [{"message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }

    llm = SlowLLM()
    loop = AgentLoop(
        config=build_query_config(),
        llm=llm,
        tools=ToolRegistry(),
        permissions=PermissionEngine(),
        ctx=SessionContext(session_id="abort-cancelled", project_root=".", original_cwd="."),
    )

    async def consume_first_run():
        return [event async for event in loop.run("first")]

    task = asyncio.create_task(consume_first_run())
    await llm.started.wait()
    loop.abort()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    llm.release.set()

    resumed_events = [event async for event in loop.run("second")]

    assert resumed_events == [{"type": "done", "content": "done"}]
    assert [message["content"] for message in loop.messages if message["role"] == "user"] == ["second"]


@pytest.mark.asyncio
async def test_task_board_blocks_dependents_after_terminal_failure():
    board = TaskBoard()
    await board.add_all(
        [
            SubTask(id="task-1", description="parent", max_attempts=1),
            SubTask(id="task-2", description="child", depends_on=["task-1"]),
            SubTask(id="task-3", description="grandchild", depends_on=["task-2"]),
        ]
    )

    assert await board.fail("task-1", "boom") is True
    assert board.get("task-1").status == TaskStatus.FAILED
    assert board.get("task-2").status == TaskStatus.BLOCKED
    assert board.get("task-3").status == TaskStatus.BLOCKED
    assert await board.claimable() == []
    assert (await board.summary()).is_done is True


@pytest.mark.asyncio
async def test_workflow_resolves_references_inside_lists():
    engine = WorkflowEngine(build_registry(CaptureArgsTool()))
    workflow = WorkflowDefinition.from_dict(
        {
            "name": "resolve-list-refs",
            "inputs": {"values": {"first": "alpha", "second": "beta"}},
            "steps": [
                {
                    "type": "tool",
                    "id": "capture",
                    "tool": "capture_args",
                    "params": {
                        "items": [
                            "$values.first",
                            {"nested": "$values.second"},
                        ]
                    },
                }
            ],
        }
    )

    ctx = await engine.execute(workflow)

    assert ctx.step_results["capture"]["data"]["items"] == ["alpha", {"nested": "beta"}]


@pytest.mark.asyncio
async def test_workflow_parallel_branches_isolate_nested_context():
    engine = WorkflowEngine(build_registry(MutatePayloadTool()))
    workflow = WorkflowDefinition.from_dict(
        {
            "name": "parallel-isolation",
            "inputs": {"shared": {"items": []}},
            "steps": [
                {
                    "type": "parallel",
                    "id": "parallel",
                    "branches": [
                        [
                            {
                                "type": "tool",
                                "id": "left",
                                "tool": "mutate_payload",
                                "params": {"payload": "$shared", "marker": "left"},
                            }
                        ],
                        [
                            {
                                "type": "tool",
                                "id": "right",
                                "tool": "mutate_payload",
                                "params": {"payload": "$shared", "marker": "right"},
                            }
                        ],
                    ],
                }
            ],
        }
    )

    ctx = await engine.execute(workflow)
    branch_results = ctx.step_results["parallel"]["branch_results"]

    assert branch_results["branch_0"]["left"]["data"]["payload"]["items"] == ["left"]
    assert branch_results["branch_1"]["right"]["data"]["payload"]["items"] == ["right"]


def test_llm_client_requires_api_key(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    with pytest.raises(LLMError, match="LLM_API_KEY"):
        LLMClient()


def test_long_term_memory_loads_entries_from_disk(tmp_path: Path):
    memory = LongTermMemory(memory_dir=tmp_path)
    memory.remember("decision-1", "Ship the fix", "decision")

    restarted = LongTermMemory(memory_dir=tmp_path)

    assert restarted.recall("decision-1") == "Ship the fix"
    assert "Ship the fix" in restarted.get_injectable_context()


def test_long_term_memory_persists_store_without_running_loop(tmp_path: Path):
    store = SqliteMemoryStore(tmp_path / "memory.db")
    memory = LongTermMemory(store=store)
    memory.remember("decision-1", "Persist to sqlite", "decision")

    restarted = LongTermMemory(store=store)

    assert restarted.recall("decision-1") == "Persist to sqlite"
    assert restarted.recall_by_category("decision") == ["Persist to sqlite"]


def test_context_compressor_uses_exact_threshold_without_rounding():
    compressor = ContextCompressor(StubLLM([]), CompactConfig(trigger_pct=0.85))
    budget = TokenBudget(budget=1000, used=849)

    assert compressor.should_compact(budget) is False

    budget.used = 850
    assert compressor.should_compact(budget) is True


@pytest.mark.asyncio
async def test_planner_extracts_wrapped_json_and_coerces_status():
    planner = Planner(
        StubLLM(
            [
                {
                    "choices": [
                        {
                            "message": {
                                "content": (
                                    "Here is the plan:\n"
                                    "```json\n"
                                    '{"steps":[{"id":"step_1","description":"Inspect logs","status":"completed"}]}\n'
                                    "```"
                                )
                            },
                            "finish_reason": "stop",
                        }
                    ]
                }
            ]
        )
    )

    plan = await planner.create_plan("Stabilize runtime", "Need a quick recovery plan")

    assert [step.id for step in plan.steps] == ["step_1"]
    assert plan.steps[0].status == StepStatus.COMPLETED


@pytest.mark.asyncio
async def test_tracer_records_async_generator_completion():
    tracer = Tracer()

    @tracer.trace("stream")
    async def stream_values():
        yield 1
        yield 2

    values = [value async for value in stream_values()]

    assert values == [1, 2]
    assert tracer.traces[-1]["name"] == "stream"
    assert tracer.traces[-1]["status"] == "success"


def test_skill_orchestrator_preserves_dependency_order(tmp_path: Path):
    learning_loop = LearningLoop(tmp_path)
    learning_loop.register(Skill(name="db_query", description="db", trigger_patterns=["db"], steps=["query"]))
    learning_loop.register(
        Skill(
            name="report_summary",
            description="summary",
            trigger_patterns=["summary"],
            steps=["summarize"],
            requires=["db_query"],
        )
    )
    learning_loop.register(
        Skill(
            name="send_email",
            description="email",
            trigger_patterns=["email"],
            steps=["send"],
            requires=["report_summary"],
        )
    )

    chain = SkillOrchestrator(learning_loop).resolve_chain(["send_email"])

    assert [skill.name for skill in chain] == ["db_query", "report_summary", "send_email"]


@pytest.mark.asyncio
async def test_tool_orchestrator_isolates_single_tool_exception():
    orchestrator = ToolOrchestrator()
    registry = build_registry(EchoTool(), BoomTool())
    tool_calls = [
        build_tool_call("echo", '{"value":"ok"}', tool_call_id="call_ok"),
        build_tool_call("boom", "{}", tool_call_id="call_boom"),
    ]

    results = await orchestrator.execute(tool_calls, registry)

    assert len(results) == 2
    assert results[0].success is True
    assert results[0].data == {"value": "ok"}
    assert results[1].success is False
    assert results[1].error == "boom"


@pytest.mark.asyncio
async def test_multi_agent_orchestrator_blocks_stalled_dependency_graph(monkeypatch):
    orchestrator = MultiAgentOrchestrator(
        llm=StubLLM([]),
        agents=[AgentDescriptor(name="worker", role=AgentRole.EXECUTOR, system_prompt="work")],
        config=OrchestrationConfig(enable_review=False),
    )

    async def fake_plan(description: str, ctx: dict) -> list[SubTask]:
        return [
            SubTask(id="task-1", description="first", depends_on=["task-2"]),
            SubTask(id="task-2", description="second", depends_on=["task-1"]),
        ]

    monkeypatch.setattr(orchestrator, "_plan", fake_plan)

    result = await orchestrator.run("cyclic graph")

    assert result.success is False
    assert {task.id: task.status for task in result.sub_tasks} == {
        "task-1": TaskStatus.BLOCKED,
        "task-2": TaskStatus.BLOCKED,
    }
    assert any("No executable tasks remain" in error for error in result.errors)


@pytest.mark.asyncio
async def test_circuit_breaker_trip_updates_global_and_local_metrics():
    collector = get_collector()
    await collector.reset()
    monitor = Monitor(log_dir="./logs")
    llm = StubLLM(
        [
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [build_tool_call("sometimes_boom", "{}", tool_call_id="call_1")],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }
        ]
    )
    loop = AgentLoop(
        config=QueryConfig(
            cwd=".",
            system_prompt="test",
            max_turns=1,
            token_budget=1000,
            tool_retry_config=RetryConfig(max_retries=0, base_delay=0, jitter=False),
        ),
        llm=llm,
        tools=build_registry(SometimesBoomTool()),
        permissions=PermissionEngine(),
        ctx=SessionContext(session_id="trip-metrics", project_root=".", original_cwd="."),
        circuit_breaker=CircuitBreaker(failure_threshold=1, recovery_timeout=60),
        monitor=monitor,
    )
    loop.permissions.add_rule("sometimes_boom", Decision.ALLOW)

    events = [event async for event in loop.run("trigger breaker")]

    assert events[0]["type"] == "interrupt"
    assert (await collector.get_metrics())["circuit_breaker_trips"] == 1
    assert monitor.get_summary()["circuit_breaker_trips"] == 1


# ---------------------------------------------------------------------------
# G0-2: LongTermMemory TTL / forget / update 测试
# ---------------------------------------------------------------------------

def test_long_term_memory_ttl_expiry(tmp_path):
    """TTL 条目过期后 recall 返回 None，get_injectable_context 排除过期条目。"""
    from memory.long_term_memory import LongTermMemory

    memory = LongTermMemory(memory_dir=tmp_path)

    # 写入带 1 秒 TTL 的条目，立即检查未过期
    memory.remember("temp-key", "expires soon", category="decision", ttl=1.0)
    assert memory.recall("temp-key") == "expires soon"
    assert "expires soon" in memory.get_injectable_context()

    # 等待过期
    time.sleep(1.2)

    # 过期后 recall 返回 None
    assert memory.recall("temp-key") is None
    # 过期条目不出现在 injectable context 中
    assert "expires soon" not in memory.get_injectable_context()


def test_long_term_memory_forget_and_update(tmp_path):
    """forget() 删除条目；update() 原地更新内容并刷新时间戳。"""
    from memory.long_term_memory import LongTermMemory

    memory = LongTermMemory(memory_dir=tmp_path)

    # 写入两条
    memory.remember("keep", "important", category="decision")
    memory.remember("drop", "not needed", category="decision")

    # forget 删除一条
    memory.forget("drop")
    assert memory.recall("drop") is None
    assert memory.recall("keep") == "important"

    # update 更新内容
    memory.update("keep", content="even more important", category="milestone")
    updated = memory.recall("keep")
    assert updated == "even more important"

    # 验证 category 已变更
    context = memory.get_injectable_context()
    assert "even more important" in context
    assert "Milestones" in context   # category=milestone 会出现在 [Completed Milestones] 下


# ── S8: 输出安全 参数级权限控制 ─────────────────────────────────


def test_output_rule_mask_api_key():
    """API key / JWT 模式匹配后脱敏为 ***REDACTED***。"""
    from permissions.engine import PermissionEngine

    engine = PermissionEngine()
    engine.add_output_rule("*", "*", engine._SENSITIVE_PATTERNS["api_key"], "mask")
    engine.add_output_rule("*", "*", engine._SENSITIVE_PATTERNS["jwt"], "mask")

    data = {
        "result": "ok",
        "token": "sk-1234567890abcdefghijklmn",
        "auth": "Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.abcdefghijklmnop.abcdefghijklmnop",
    }

    sanitized = engine.sanitize_output("http_client", data)
    result_str = str(sanitized)
    assert "sk-1234567890abcdefghijklmn" not in result_str
    assert "***REDACTED***" in result_str
    assert "eyJ" not in result_str  # JWT header should be masked


def test_output_rule_check_violations():
    """check_output 返回违规列表，含匹配片段。"""
    from permissions.engine import PermissionEngine

    engine = PermissionEngine()
    engine.add_output_rule("*", "*", engine._SENSITIVE_PATTERNS["credit_card"], "mask")
    engine.add_output_rule("*", "*", engine._SENSITIVE_PATTERNS["email"], "mask")

    data = "Contact: alice@example.com, card: 4111-1111-1111-1111"
    violations = engine.check_output("echo", data)
    assert len(violations) >= 1
    patterns = [v["pattern"] for v in violations]
    assert any("email" in engine._SENSITIVE_PATTERNS and p == engine._SENSITIVE_PATTERNS["email"] for p in patterns) or \
           any("credit" in engine._SENSITIVE_PATTERNS and p == engine._SENSITIVE_PATTERNS["credit_card"] for p in patterns)


def test_output_rule_tool_specific():
    """仅在匹配的工具上应用输出规则。"""
    from permissions.engine import PermissionEngine

    engine = PermissionEngine()
    engine.add_output_rule("http_client", "*", engine._SENSITIVE_PATTERNS["api_key"], "mask")

    data = {"result": "secret: sk-abcdefghijklmnopqrstuvwxyz"}

    # http_client 工具输出会被脱敏
    s1 = engine.sanitize_output("http_client", data)
    assert "sk-abcdefghijklmnopqrstuvwxyz" not in str(s1)

    # echo 工具输出不匹配规则，保留原值
    s2 = engine.sanitize_output("echo", data)
    assert "sk-abcdefghijklmnopqrstuvwxyz" in str(s2)


def test_output_rule_none_data():
    """None 数据直接返回，不抛异常。"""
    from permissions.engine import PermissionEngine

    engine = PermissionEngine()
    engine.add_output_rule("*", "*", r".*", "mask")
    assert engine.sanitize_output("any_tool", None) is None


def test_output_rule_default_rules():
    """default_output_rules 提供一组推荐的生产规则。"""
    from permissions.engine import PermissionEngine

    engine = PermissionEngine()
    rules = PermissionEngine.default_output_rules()
    assert len(rules) >= 3  # api_key, jwt, credit_card, ssn
    for r in rules:
        engine._output_rules.append(r)

    test_data = "JWT: eyJhbGciOiJIUzI1NiJ9.dGVzdC1zZWdtZW50.dGVzdC1zaWdu, key: sk-live-1234567890abcdefghijklmnopqrstuv"
    sanitized = str(engine.sanitize_output("read_file", test_data))
    assert "eyJ" not in sanitized
    assert "sk-live" not in sanitized
    assert "***REDACTED***" in sanitized


# ── S4: RAG 向量检索接入 LongTermMemory ────────────────────────


def test_ltm_semantic_search_cosine():
    """cosine_similarity 计算正确。"""
    from memory.long_term_memory import LongTermMemory

    a = [1.0, 0.0, 0.0]
    b = [0.0, 1.0, 0.0]
    c = [1.0, 0.0, 0.0]

    assert LongTermMemory._cosine_similarity(a, b) == 0.0  # 正交
    assert LongTermMemory._cosine_similarity(a, c) == 1.0  # 同向
    assert LongTermMemory._cosine_similarity([], []) == 0.0
    assert LongTermMemory._cosine_similarity([0.0, 0.0], [0.0, 0.0]) == 0.0


def test_ltm_remember_with_embedding(tmp_path):
    """remember() 带 embedding 参数正常存储。"""
    from memory.long_term_memory import LongTermMemory

    ltm = LongTermMemory(memory_dir=tmp_path)
    ltm.remember("doc1", "Python is great", category="decision", embedding=[0.1, 0.2, 0.3])
    ltm.remember("doc2", "Java is verbose", category="decision", embedding=[0.3, 0.4, 0.5])

    entry1 = ltm._entries[ltm._scoped_key("doc1")]
    assert entry1.embedding == [0.1, 0.2, 0.3]

    # 从文件恢复后 embedding 仍在
    ltm2 = LongTermMemory(memory_dir=tmp_path)
    entry2 = ltm2._entries[ltm2._scoped_key("doc1")]
    assert entry2.embedding == [0.1, 0.2, 0.3]


def test_ltm_search_similar_topk(tmp_path):
    """search_similar 返回 top-k 最相似条目。"""
    from memory.long_term_memory import LongTermMemory

    ltm = LongTermMemory(memory_dir=tmp_path)
    ltm.remember("a", "内容A", embedding=[0.9, 0.1, 0.0])
    ltm.remember("b", "内容B", embedding=[0.5, 0.5, 0.0])
    ltm.remember("c", "内容C", embedding=[0.1, 0.9, 0.0])

    # 查询接近 A 的向量
    query = [0.85, 0.15, 0.0]
    results = ltm.search_similar(query, top_k=2)
    assert len(results) == 2
    assert results[0][0] == "内容A"  # 最相似
    assert results[0][1] > results[1][1]


def test_ltm_search_similar_min_score(tmp_path):
    """min_score 过滤低分结果。"""
    from memory.long_term_memory import LongTermMemory

    ltm = LongTermMemory(memory_dir=tmp_path)
    ltm.remember("close", "接近", embedding=[0.8, 0.2])
    ltm.remember("far", "远离", embedding=[0.1, 0.9])

    query = [0.9, 0.1]
    results = ltm.search_similar(query, top_k=5, min_score=0.9)
    assert len(results) == 1
    assert results[0][0] == "接近"


def test_ltm_search_skips_expired_and_no_embedding(tmp_path):
    """search_similar 跳过过期条目和无 embedding 的条目。"""
    from memory.long_term_memory import LongTermMemory

    ltm = LongTermMemory(memory_dir=tmp_path)
    # 无 embedding 的条目
    ltm.remember("no_emb", "无向量")
    # 有 embedding 的条目
    ltm.remember("has_emb", "有向量", embedding=[0.5, 0.5])
    # 已过期的条目
    ltm.remember("expired", "已过期", embedding=[0.7, 0.3], ttl=-1)
    # 强制过期
    scoped = ltm._scoped_key("expired")
    if scoped in ltm._entries:
        ltm._entries[scoped].expires_at = time.time() - 1

    results = ltm.search_similar([0.5, 0.5], top_k=10)
    assert len(results) == 1
    assert results[0][0] == "有向量"


# ── S6: Skill 版本管理与回滚 ────────────────────────────────


def test_skill_register_archives_old_version(tmp_path):
    """register() 覆盖已有 Skill 时，旧版本存入 _version_history。"""
    from memory.learning_loop import LearningLoop, Skill

    loop = LearningLoop(tmp_path)
    v1 = Skill(name="deploy", description="V1 deploy", trigger_patterns=["deploy"], steps=["step1"], version="1.0.0")
    loop.register(v1)

    v2 = Skill(name="deploy", description="V2 deploy", trigger_patterns=["deploy"], steps=["step1", "step2"], version="2.0.0")
    loop.register(v2)

    assert loop.skills["deploy"].version == "2.0.0"
    history = loop.get_version_history("deploy")
    assert len(history) == 1
    assert history[0].version == "1.0.0"
    assert history[0].description == "V1 deploy"


def test_skill_rollback_to_previous(tmp_path):
    """rollback() 不指定版本时，恢复到上一个版本。"""
    from memory.learning_loop import LearningLoop, Skill

    loop = LearningLoop(tmp_path)
    v1 = Skill(name="lint", description="Lint V1", trigger_patterns=["lint"], steps=["check"], version="1.0.0")
    v2 = Skill(name="lint", description="Lint V2", trigger_patterns=["lint"], steps=["check", "fix"], version="2.0.0")
    loop.register(v1)
    loop.register(v2)

    restored = loop.rollback("lint")
    assert restored is not None
    assert loop.skills["lint"].version == "1.0.0"
    assert loop.skills["lint"].description == "Lint V1"


def test_skill_rollback_to_specific_version(tmp_path):
    """rollback() 指定 target_version 时，恢复到该版本。"""
    from memory.learning_loop import LearningLoop, Skill

    loop = LearningLoop(tmp_path)
    for ver, desc in [("1.0.0", "V1"), ("2.0.0", "V2"), ("3.0.0", "V3")]:
        loop.register(Skill(name="test", description=desc, trigger_patterns=["test"], steps=["run"], version=ver))

    restored = loop.rollback("test", target_version="1.0.0")
    assert restored.version == "1.0.0"
    assert loop.skills["test"].description == "V1"


def test_skill_rollback_nonexistent(tmp_path):
    """回滚不存在的 Skill 返回 None。"""
    from memory.learning_loop import LearningLoop

    loop = LearningLoop(tmp_path)
    assert loop.rollback("nonexistent") is None


def test_skill_update_skill_archives_and_preserves_stats(tmp_path):
    """update_skill() 归档旧版本并保留 success_count/last_used。"""
    from memory.learning_loop import LearningLoop, Skill

    loop = LearningLoop(tmp_path)
    v1 = Skill(name="test", description="Original", trigger_patterns=["test"], steps=["s1"], version="1.0.0")
    loop.register(v1)
    loop.record(v1, success=True)

    v2 = Skill(name="test", description="Updated", trigger_patterns=["test"], steps=["s1", "s2"], version="2.0.0")
    loop.update_skill(v2)

    assert loop.skills["test"].version == "2.0.0"
    assert loop.skills["test"].success_count == 1  # 保留了统计信息
    assert len(loop.get_version_history("test")) == 1
    assert loop.get_version_history("test")[0].version == "1.0.0"


def test_skill_version_history_limit(tmp_path):
    """版本历史最多保留 10 个版本。"""
    from memory.learning_loop import LearningLoop, Skill

    loop = LearningLoop(tmp_path)
    for i in range(12):
        loop.register(Skill(name="s", description=f"V{i}", trigger_patterns=["s"], steps=[f"s{i}"], version=f"{i}.0.0"))

    assert len(loop.get_version_history("s")) == 10
    # 最旧版（V0）已丢弃
    assert loop.get_version_history("s")[-1].description == "V1"


# ── S3: 失败模式结构化案例库 ────────────────────────────────


def test_failure_pattern_record_and_match(tmp_path):
    """record() 记录失败案例，search() 精确匹配。"""
    from memory.failure_patterns import FailurePatternStore

    store = FailurePatternStore(tmp_path)
    store.record("Connection refused to 192.168.1.1:8080", category="network", resolution="Check network connectivity")

    results = store.search("Connection refused to 10.0.0.1:9090")
    assert len(results) >= 1
    assert results[0].category == "network"
    assert results[0].resolution == "Check network connectivity"


def test_failure_pattern_deduplication(tmp_path):
    """相同签名去重：合并到同一模式，failure_count 递增。"""
    from memory.failure_patterns import FailurePatternStore

    store = FailurePatternStore(tmp_path)
    store.record("Timeout after 30 seconds", category="timeout", resolution="Increase timeout to 60s")
    store.record("Timeout after 45 seconds", category="timeout")

    sig = store._normalize("Timeout after 30 seconds")
    pattern = store.get_by_signature(sig)
    assert pattern.failure_count == 2
    assert len(pattern.messages) == 2
    # 已有 resolution 不会被空白覆盖
    assert pattern.resolution == "Increase timeout to 60s"


def test_failure_pattern_suggest(tmp_path):
    """suggest() 为新错误推荐最佳修复方案。"""
    from memory.failure_patterns import FailurePatternStore

    store = FailurePatternStore(tmp_path)
    store.record("Permission denied: /etc/config", category="permission", resolution="Run with sudo")
    store.record("File not found: /tmp/data.json", category="io_error")

    suggestion = store.suggest("Permission denied: /var/log/app.log")
    assert suggestion == "Run with sudo"


def test_failure_pattern_mark_resolved(tmp_path):
    """mark_resolved() 递增 success_count。"""
    from memory.failure_patterns import FailurePatternStore

    store = FailurePatternStore(tmp_path)
    store.record("Disk full on /dev/sda1", category="resource", resolution="Clean up disk space")
    sig = store._normalize("Disk full on /dev/sda1")

    store.mark_resolved(sig)
    pattern = store.get_by_signature(sig)
    assert pattern.success_count == 1


def test_failure_pattern_stats(tmp_path):
    """stats() 返回正确的统计信息。"""
    from memory.failure_patterns import FailurePatternStore

    store = FailurePatternStore(tmp_path)
    store.record("Error A", category="tool_error", resolution="Fix A")
    store.record("Error B", category="llm_error", resolution="Fix B")
    store.record("Error C", category="tool_error")
    store.mark_resolved(store._normalize("Error A"))

    stats = store.stats()
    assert stats["total_patterns"] == 3  # Error A, Error B, Error C — 字母未被normalize，三个独立签名
    assert stats["total_failures"] >= 3
    assert stats["with_resolution"] >= 1


def test_failure_pattern_persistence(tmp_path):
    """模式持久化到 JSON 文件，重新加载后可恢复。"""
    from memory.failure_patterns import FailurePatternStore

    store1 = FailurePatternStore(tmp_path)
    store1.record("Memory exhausted in worker-42", category="resource", resolution="Restart worker")

    store2 = FailurePatternStore(tmp_path)
    sig = store2._normalize("Memory exhausted in worker-42")
    pattern = store2.get_by_signature(sig)
    assert pattern is not None
    assert pattern.category == "resource"
    assert pattern.resolution == "Restart worker"


# ── S5: DAG 任务依赖图 ──────────────────────────────────────


def test_dag_validate_valid():
    """无环 DAG 通过验证，返回拓扑序和层级。"""
    from multi_agent.dag import DAGValidator, DAGNode

    nodes = [
        DAGNode(id="a", depends_on=[]),
        DAGNode(id="b", depends_on=["a"]),
        DAGNode(id="c", depends_on=["a"]),
        DAGNode(id="d", depends_on=["b", "c"]),
    ]
    result = DAGValidator.validate(nodes)
    assert result.valid
    assert result.nodes == ["a", "b", "c", "d"] or result.nodes == ["a", "c", "b", "d"]
    assert len(result.levels) == 3  # a | b,c | d
    assert result.levels[0] == ["a"]


def test_dag_validate_cycle():
    """含环 DAG 被检出，返回环列表。"""
    from multi_agent.dag import DAGValidator, DAGNode

    nodes = [
        DAGNode(id="a", depends_on=["b"]),
        DAGNode(id="b", depends_on=["c"]),
        DAGNode(id="c", depends_on=["a"]),
    ]
    result = DAGValidator.validate(nodes)
    assert not result.valid
    assert result.cycles is not None and len(result.cycles) >= 1
    assert "Cycle detected" in (result.error or "")


def test_dag_validate_missing_dependency():
    """引用不存在的依赖节点时报错。"""
    from multi_agent.dag import DAGValidator, DAGNode

    nodes = [
        DAGNode(id="a", depends_on=["nonexistent"]),
    ]
    result = DAGValidator.validate(nodes)
    assert not result.valid
    assert "missing node" in (result.error or "").lower()


def test_dag_export_mermaid():
    """export_mermaid 生成正确的 Mermaid 流程图。"""
    from multi_agent.dag import DAGValidator, DAGNode

    nodes = [
        DAGNode(id="start", depends_on=[]),
        DAGNode(id="end", depends_on=["start"]),
    ]
    mermaid = DAGValidator.export_mermaid(nodes)
    assert "graph TD" in mermaid
    assert "start --> end" in mermaid


def test_dag_sub_tasks_conversion():
    """sub_tasks_to_dag_nodes 正确转换 SubTask 列表。"""
    from multi_agent.types import SubTask, AgentRole
    from multi_agent.dag import sub_tasks_to_dag_nodes

    tasks = [
        SubTask(id="t1", description="Task 1", depends_on=[], assigned_role=AgentRole.EXECUTOR),
        SubTask(id="t2", description="Task 2", depends_on=["t1"], assigned_role=AgentRole.REVIEWER),
    ]
    nodes = sub_tasks_to_dag_nodes(tasks)
    assert len(nodes) == 2
    assert nodes[0].id == "t1"
    assert nodes[1].depends_on == ["t1"]
    assert nodes[1].metadata["assigned_role"] == "reviewer"


def test_dag_export_dot():
    """export_dot 生成正确的 DOT 格式。"""
    from multi_agent.dag import DAGValidator, DAGNode

    nodes = [
        DAGNode(id="x", depends_on=[]),
        DAGNode(id="y", depends_on=["x"]),
    ]
    dot = DAGValidator.export_dot(nodes)
    assert "digraph G" in dot
    assert "x -> y" in dot


# ── S7: 模型能力地图自动化探测 ──────────────────────────────


def test_model_profiler_offline_mode():
    """无 LLM 时 run_all 产生 skipped 结果，不抛异常。"""
    import asyncio
    from evaluation.model_profiler import ModelProfiler

    profiler = ModelProfiler(model_name="test-model")
    cap_map = asyncio.run(profiler.run_all(llm=None, timeout=10))

    assert cap_map.model_name == "test-model"
    assert len(cap_map.context_decay) == 1
    assert "skipped" in cap_map.context_decay[0].detail.lower()
    assert len(cap_map.tool_accuracy) == 1
    assert len(cap_map.long_range_stability) == 1


def test_model_profiler_summary():
    """summary() 输出模型名和分数。"""
    from evaluation.model_profiler import CapabilityMap, ProfilerResult

    cap_map = CapabilityMap(model_name="gpt-4")
    cap_map.context_decay = [
        ProfilerResult(test_name="needle_10%", passed=True, score=1.0, detail="Found"),
    ]
    cap_map.tool_accuracy = [
        ProfilerResult(test_name="tool_select", passed=False, score=0.0, detail="Miss"),
    ]
    summary = cap_map.summary()
    assert "gpt-4" in summary
    assert "0.50" in summary  # overall: (1.0 + 0.0) / 2 = 0.50


def test_capability_map_to_dict():
    """to_dict() 可序列化。"""
    from evaluation.model_profiler import CapabilityMap, ProfilerResult
    import json

    cap_map = CapabilityMap(model_name="test")
    cap_map.context_decay = [
        ProfilerResult(test_name="t1", passed=True, score=0.9, detail="ok"),
    ]
    d = cap_map.to_dict()
    assert d["model_name"] == "test"
    assert d["overall_score"] == 0.9
    json.dumps(d)  # 应可序列化


def test_profiler_result_defaults():
    """ProfilerResult 默认值正确。"""
    from evaluation.model_profiler import ProfilerResult

    r = ProfilerResult(test_name="test", passed=True, score=1.0)
    assert r.elapsed_ms == 0.0
    assert r.tokens_used == 0
    assert r.detail == ""


# ── S12: 三层评估指标 + A/B 框架 + 自动止损回滚 ──────────────


def test_eval_metric_passed():
    """EvalMetric.passed 根据 direction 和 threshold 正确判定。"""
    from evaluation.metrics import EvalMetric, MetricLayer

    m1 = EvalMetric(name="score", layer=MetricLayer.QUALITY, value=0.8, threshold=0.7, direction="higher")
    assert m1.passed

    m2 = EvalMetric(name="latency", layer=MetricLayer.EXECUTION, value=200, threshold=100, direction="lower")
    assert not m2.passed


def test_eval_report_overall_score():
    """EvalReport.overall_score 为所有 metric 值的平均。"""
    from evaluation.metrics import EvalReport, EvalMetric, MetricLayer

    report = EvalReport(
        run_id="r1", variant="control",
        metrics=[
            EvalMetric("a", MetricLayer.EXECUTION, 0.9, 0.7),
            EvalMetric("b", MetricLayer.QUALITY, 0.5, 0.6),
        ],
    )
    assert report.overall_score == 0.7  # (0.9 + 0.5) / 2
    assert report.pass_rate == 0.5


def test_ab_test_winner():
    """A/B 实验正确判定胜者。"""
    from evaluation.metrics import ABTestRunner, ABConfig, EvalReport, EvalMetric, MetricLayer

    config = ABConfig(experiment_id="test1", min_samples=3)
    runner = ABTestRunner(config)

    # 对照组平均 0.6
    for i in range(3):
        runner.add_report(EvalReport(
            run_id=f"c{i}", variant="control",
            metrics=[EvalMetric("s", MetricLayer.QUALITY, 0.6, 0.5)],
        ))

    # 实验组平均 0.8
    for i in range(3):
        runner.add_report(EvalReport(
            run_id=f"e{i}", variant="experiment",
            metrics=[EvalMetric("s", MetricLayer.QUALITY, 0.8, 0.5)],
        ))

    result = runner.finalize()
    assert result.winner == "experiment"
    assert result.lift > 0.3


def test_ab_test_auto_rollback():
    """实验组表现差于阈值时自动回滚。"""
    from evaluation.metrics import ABTestRunner, ABConfig, EvalReport, EvalMetric, MetricLayer

    rollback_called = []
    def on_rollback(result):
        rollback_called.append(result.reason)

    config = ABConfig(experiment_id="test2", min_samples=2, auto_rollback=True, rollback_threshold=-0.05)
    runner = ABTestRunner(config, on_rollback=on_rollback)

    # 对照组平均 0.8
    for i in range(2):
        runner.add_report(EvalReport(run_id=f"c{i}", variant="control",
            metrics=[EvalMetric("s", MetricLayer.QUALITY, 0.8, 0.5)]))

    # 实验组平均 0.5 (差 37.5%）
    for i in range(2):
        runner.add_report(EvalReport(run_id=f"e{i}", variant="experiment",
            metrics=[EvalMetric("s", MetricLayer.QUALITY, 0.5, 0.5)]))

    result = runner.finalize()
    assert result.rolled_back
    assert result.winner == "control"
    assert len(rollback_called) == 1


def test_ab_test_insufficient_samples():
    """样本不足时不判定胜者。"""
    from evaluation.metrics import ABTestRunner, ABConfig, EvalReport, EvalMetric, MetricLayer

    config = ABConfig(experiment_id="test3", min_samples=5)
    runner = ABTestRunner(config)
    runner.add_report(EvalReport(run_id="c1", variant="control",
        metrics=[EvalMetric("s", MetricLayer.QUALITY, 0.7, 0.5)]))

    result = runner.finalize()
    assert result.winner is None
    assert "Insufficient" in result.reason


def test_make_metrics_helpers():
    """快捷指标生成函数正确。"""
    from evaluation.metrics import make_execution_metrics, make_quality_metrics, make_value_metrics

    exec_metrics = make_execution_metrics(latency_ms=200, tokens=500, success=True)
    assert len(exec_metrics) == 3
    assert exec_metrics[2].value == 1.0  # success=True

    quality = make_quality_metrics(llm_score=0.9, match_score=0.85)
    assert len(quality) == 2

    value = make_value_metrics(task_completed=True, user_satisfaction=0.9, cost_cents=5)
    assert len(value) == 3


# ── S16: 检查点/恢复 + 异步任务队列 + 心跳监控 ──────────────


def test_task_checkpoint_serialize():
    """TaskCheckpoint 可序列化/反序列化。"""
    from task_queue import TaskCheckpoint, TaskState

    cp = TaskCheckpoint(
        task_id="t1", state=TaskState.RUNNING, progress=0.5,
        turn_count=3, budget_used=1500,
        pending_interrupts=[{"type": "clarification", "msg": "Confirm?"}],
        metadata={"origin": "test"},
    )
    data = cp.to_dict()
    restored = TaskCheckpoint.from_dict(data)
    assert restored.task_id == "t1"
    assert restored.state == TaskState.RUNNING
    assert restored.progress == 0.5
    assert len(restored.pending_interrupts) == 1


def test_heartbeat_monitor_alive():
    """HeartbeatMonitor 正确判定存活状态。"""
    from task_queue import HeartbeatMonitor

    monitor = HeartbeatMonitor(timeout_seconds=10)
    monitor.record("task-1", progress=0.5)
    assert monitor.is_alive("task-1")
    assert monitor.get_progress("task-1") == 0.5


def test_heartbeat_monitor_stale():
    """超时后 is_alive 返回 False。"""
    from task_queue import HeartbeatMonitor

    monitor = HeartbeatMonitor(timeout_seconds=0.001)
    monitor.record("task-1")
    time.sleep(0.01)
    assert not monitor.is_alive("task-1")


def test_heartbeat_monitor_stats():
    """stats() 正确统计存活/僵死数量。"""
    from task_queue import HeartbeatMonitor

    monitor = HeartbeatMonitor(timeout_seconds=10)
    monitor.record("a")
    monitor.record("b")
    s = monitor.stats()
    assert s["total_tracked"] == 2
    assert s["alive"] == 2


def test_task_queue_enqueue_and_process(tmp_path):
    """TaskQueue 入队并处理一个简单任务。"""
    import asyncio
    from task_queue import TaskQueue

    async def _run():
        queue = TaskQueue(checkpoint_dir=tmp_path, max_concurrent=2)

        async def my_task():
            return "done"

        await queue.enqueue("t1", my_task())
        await queue.process_all()
        result = await queue.get_result("t1")
        assert result == "done"
        state = await queue.get_state("t1")
        assert state.value == "completed"

    asyncio.run(_run())


def test_task_queue_error_handling(tmp_path):
    """任务异常被捕获，记录到 _errors。"""
    import asyncio
    from task_queue import TaskQueue

    async def _run():
        queue = TaskQueue(checkpoint_dir=tmp_path)

        async def failing():
            raise ValueError("boom")

        await queue.enqueue("fail-1", failing())
        await queue.process_all()
        error = await queue.get_error("fail-1")
        assert "boom" in error
        state = await queue.get_state("fail-1")
        assert state.value == "failed"

    asyncio.run(_run())


def test_task_queue_checkpoint_persistence(tmp_path):
    """检查点持久化到 JSON 文件，可重新加载。"""
    import asyncio
    from task_queue import TaskQueue, TaskState

    async def _run():
        queue = TaskQueue(checkpoint_dir=tmp_path)

        async def quick():
            return "ok"

        await queue.enqueue("cp-1", quick())
        await queue.process_all()

        # 加载检查点
        cp = await queue.load_checkpoint("cp-1")
        assert cp is not None
        assert cp.state == TaskState.COMPLETED
        assert cp.progress == 1.0

    asyncio.run(_run())


def test_task_queue_stats(tmp_path):
    """stats() 返回正确的队列统计。"""
    import asyncio
    from task_queue import TaskQueue

    async def _run():
        queue = TaskQueue(checkpoint_dir=tmp_path, max_concurrent=3)

        async def ok():
            return "x"

        await queue.enqueue("a", ok())
        await queue.enqueue("b", ok())
        await queue.process_all()

        s = await queue.stats()
        assert s["total"] == 2
        assert s["completed"] == 2

    asyncio.run(_run())


def test_task_queue_load_checkpoint_missing(tmp_path):
    """load_checkpoint 文件不存在时返回 None。"""
    import asyncio
    from task_queue import TaskQueue

    async def _run():
        queue = TaskQueue(checkpoint_dir=tmp_path)
        cp = await queue.load_checkpoint("nonexistent")
        assert cp is None

    asyncio.run(_run())


def test_task_queue_pause(tmp_path):
    """pause() 将 RUNNING/QUEUED 任务设为 PAUSED 并保存检查点。"""
    import asyncio
    from task_queue import TaskQueue, TaskState

    async def _run():
        queue = TaskQueue(checkpoint_dir=tmp_path, max_concurrent=1)

        async def slow():
            await asyncio.sleep(0.01)
            return "done"

        await queue.enqueue("p1", slow())

        # 不等待完成，直接 pause（此时状态为 QUEUED）
        result = await queue.pause("p1")
        assert result is True
        state = await queue.get_state("p1")
        assert state == TaskState.PAUSED

        # 验证检查点已持久化
        cp = await queue.load_checkpoint("p1")
        assert cp is not None
        assert cp.state == TaskState.PAUSED

        await queue.process_all()
        assert await queue.get_state("p1") == TaskState.PAUSED
        assert await queue.get_result("p1") is None

    asyncio.run(_run())


def test_task_queue_resume_from_checkpoint(tmp_path):
    """resume_from_checkpoint 正确恢复并执行 PAUSED 任务。"""
    import asyncio
    from task_queue import TaskQueue, TaskState

    async def _run():
        queue = TaskQueue(checkpoint_dir=tmp_path, max_concurrent=1)

        async def quick():
            return "resumed"

        # 先入队并暂停
        await queue.enqueue("r1", quick())
        await queue.pause("r1")

        # 从检查点恢复
        def factory(cp):
            assert cp.state == TaskState.PAUSED
            return quick()

        tid = await queue.resume_from_checkpoint("r1", factory)
        assert tid == "r1"

        await queue.process_all()
        result = await queue.get_result("r1")
        assert result == "resumed"
        state = await queue.get_state("r1")
        assert state == TaskState.COMPLETED

    asyncio.run(_run())


def test_task_queue_process_all_timeout(tmp_path):
    """process_all 在超时时触发 TimeoutError。"""
    import asyncio
    from task_queue import TaskQueue

    async def _run():
        queue = TaskQueue(checkpoint_dir=tmp_path, max_concurrent=1)

        async def infinite():
            await asyncio.sleep(10)
            return "never"

        await queue.enqueue("t1", infinite())

        try:
            await queue.process_all(timeout=0.05)
            assert False, "Expected TimeoutError"
        except asyncio.TimeoutError:
            pass  # expected

    asyncio.run(_run())

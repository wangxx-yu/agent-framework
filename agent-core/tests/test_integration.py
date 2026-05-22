"""端到端冒烟测试 —— 覆盖 AgentLoop、AgentService、Config、OutputSanitizer、LTM、Metrics 全链路。"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest

from agent_loop import AgentLoop, QueryConfig
from api.schemas import ChatRequest
from api.server import AgentService
from config import Config
from core.context import SessionContext
from core.llm import LLMClient
from interrupts.interrupt import InterruptHandler
from memory.long_term_memory import LongTermMemory
from observability.metrics import MetricsCollector
from permissions.engine import Decision, PermissionEngine
from safety.output_sanitizer import BasicRegexSanitizer
from tools.registry import ToolRegistry

# conftest fixtures are auto-discovered; avoid redefining homonyms here


# ── AgentLoop 端到端 ─────────────────────────────────────

@pytest.mark.asyncio
@pytest.mark.integration
async def test_agent_loop_full_run_tool_call_to_done():
    """Stub LLM 返回 tool_calls → AgentLoop 执行工具 → 返回 tool_results → 再次调用 LLM → done。"""
    registry = ToolRegistry()
    registry.register(_make_echo_tool())

    permissions = PermissionEngine()
    permissions.add_rule("echo", Decision.ALLOW)

    # 第一轮 LLM 返回 tool_calls，第二轮返回 content
    llm = _StubLLM(responses=[
        _make_tool_call_response("echo", {"value": "hello"}, tool_call_id="call_1"),
        _make_text_response("任务完成：echo 返回 hello"),
    ])

    config = QueryConfig(cwd=str(Path.cwd()), system_prompt="test", max_turns=5)
    ctx = SessionContext(session_id="int-001", project_root=str(Path.cwd()), original_cwd=str(Path.cwd()))

    loop = AgentLoop(
        config=config,
        llm=llm,
        tools=registry,
        permissions=permissions,
        ctx=ctx,
        interrupt_handler=InterruptHandler(),
    )

    events = []
    async for event in loop.run("执行 echo"):
        events.append(event)

    event_types = [e["type"] for e in events]
    assert "tool_results" in event_types
    assert "done" in event_types

    done_event = next(e for e in events if e["type"] == "done")
    assert "任务完成" in done_event.get("content", "")


@pytest.mark.asyncio
@pytest.mark.integration
async def test_agent_loop_interrupt_on_tool_failure():
    """工具执行失败 → 发出 interrupt 事件。"""
    registry = _make_failing_registry()
    permissions = _make_allow_all_permissions()

    llm = _StubLLM(responses=[_make_tool_call_response("fail_tool", {})])

    config = QueryConfig(cwd=str(Path.cwd()), system_prompt="test", max_turns=5)
    ctx = SessionContext(session_id="int-002", project_root=str(Path.cwd()), original_cwd=str(Path.cwd()))

    loop = AgentLoop(
        config=config, llm=llm, tools=registry, permissions=permissions, ctx=ctx,
        interrupt_handler=InterruptHandler(),
    )

    events = []
    async for event in loop.run("触发失败"):
        events.append(event)

    interrupts = [e for e in events if e["type"] == "interrupt"]
    assert len(interrupts) >= 1


# ── AgentService 端到端 ──────────────────────────────────

@pytest.mark.asyncio
@pytest.mark.integration
async def test_agent_service_create_and_run():
    """AgentService 创建 session → run → 拿到 done 响应。"""
    registry = _make_echo_registry()
    permissions = _make_allow_all_permissions()
    llm = _StubLLM(responses=[_make_text_response("完成")])

    service = AgentService(llm, registry, permissions)

    req = ChatRequest(prompt="hello", system_prompt="test")
    resp = await service.run("sess-001", req)

    assert resp.success
    assert resp.content == "完成"
    assert resp.session_id == "sess-001"


@pytest.mark.asyncio
@pytest.mark.integration
async def test_agent_service_session_persistence():
    """同一 session_id 的两次调用共享消息历史。"""
    registry = _make_echo_registry()
    permissions = _make_allow_all_permissions()
    llm = _StubLLM(responses=[
        _make_text_response("第一次"),
        _make_text_response("第二次"),
    ])

    service = AgentService(llm, registry, permissions)

    resp1 = await service.run("sess-002", ChatRequest(prompt="hello1", system_prompt="test"))
    assert resp1.success

    resp2 = await service.run("sess-002", ChatRequest(prompt="hello2", system_prompt="test"))
    assert resp2.success

    # 验证消息历史累加
    loop = service._loops["sess-002"]
    message_count = len(loop.messages)
    assert message_count >= 2  # 至少一问一答


@pytest.mark.asyncio
@pytest.mark.integration
async def test_agent_service_get_session_info():
    """get_session_info 返回正确的 session 元数据。"""
    registry = _make_echo_registry()
    permissions = _make_allow_all_permissions()
    llm = _StubLLM(responses=[_make_text_response("done")])

    service = AgentService(llm, registry, permissions)
    await service.run("sess-003", ChatRequest(prompt="hello"))

    info = await service.get_session_info("sess-003")
    assert info is not None
    assert info.session_id == "sess-003"
    assert info.message_count >= 1


@pytest.mark.asyncio
@pytest.mark.integration
async def test_agent_service_delete_session():
    """delete_session 清理 session 数据。"""
    registry = _make_echo_registry()
    permissions = _make_allow_all_permissions()
    llm = _StubLLM(responses=[_make_text_response("done")])

    service = AgentService(llm, registry, permissions)
    await service.run("sess-004", ChatRequest(prompt="hello"))

    await service.delete_session("sess-004")

    # session 被删除后不可查询
    info = await service.get_session_info("sess-004")
    assert info is None


# ── Config 端到端 ────────────────────────────────────────

@pytest.mark.integration
def test_config_creates_llm_client_with_params(monkeypatch):
    """Config 参数正确传递到 LLMClient。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-cfg")
    monkeypatch.setenv("LLM_MODEL", "cfg-model")
    monkeypatch.setenv("LLM_BASE_URL", "https://cfg.example.com/v1")
    monkeypatch.setenv("LLM_FALLBACK_MODEL", "fb-cfg")

    cfg = Config.from_env()

    client = LLMClient(
        api_key=cfg.llm_api_key,
        base_url=cfg.llm_base_url,
        model=cfg.llm_model,
        fallback_model=cfg.llm_fallback_model or None,
    )

    assert client._api_key == "sk-cfg"
    assert client.model == "cfg-model"


@pytest.mark.integration
def test_config_builds_tools_and_permissions():
    """Config.build_tools() 和 build_permissions() 返回可用的对象。"""
    cfg = Config.from_env()

    kit = cfg.build_tools()
    assert kit.get("bash") is not None
    assert kit.get("file_read") is not None

    perms = cfg.build_permissions()
    assert perms.check("bash") == Decision.ALLOW


# ── OutputSanitizer 端到端 ───────────────────────────────

@pytest.mark.asyncio
@pytest.mark.integration
async def test_output_sanitizer_in_agent_loop():
    """BasicRegexSanitizer 在 AgentLoop 中对 done 事件做 XSS 清洗和 API key 掩码。"""
    registry = _make_echo_registry()
    permissions = _make_allow_all_permissions()
    sanitizer = BasicRegexSanitizer()

    # LLM 返回包含 <script> 和长 API key 的内容（16+ 字符才匹配默认模式）
    llm = _StubLLM(responses=[_make_text_response(
        "结果：<script>alert(1)</script>，密钥=sk-a1b2c3d4e5f6g7h8i9j0"
    )])

    config = QueryConfig(cwd=str(Path.cwd()), system_prompt="test", max_turns=5)
    ctx = SessionContext(session_id="int-san", project_root=str(Path.cwd()), original_cwd=str(Path.cwd()))

    loop = AgentLoop(
        config=config, llm=llm, tools=registry, permissions=permissions, ctx=ctx,
        interrupt_handler=InterruptHandler(),
        output_sanitizer=sanitizer,
    )

    events = []
    async for event in loop.run("测试"):
        events.append(event)

    done = next(e for e in events if e["type"] == "done")
    content = done.get("content", "")
    # XSS 标签被 HTML 转义（&lt;script&gt;），原始 <script> 不再存在
    assert "<script>" not in content
    # API key 被掩码
    assert "sk-a1b2c3d4e5f6g7h8i9j0" not in content


# ── LongTermMemory 端到端 ────────────────────────────────

@pytest.mark.asyncio
@pytest.mark.integration
async def test_ltm_store_load_forget_cycle(tmp_path):
    """LTM 完整生命周期：remember → recall → TTL 过期 → forget。"""
    store_dir = tmp_path / "ltm_dir"
    ltm = LongTermMemory(memory_dir=store_dir)

    # remember
    ltm.remember("test-key", "test-content", ttl=1)
    assert "test-key" in ltm._entries

    # recall 返回内容
    content = ltm.recall("test-key")
    assert content == "test-content"

    # TTL 过期：直接修改 entry 的 expires_at
    entry = ltm._entries["test-key"]
    entry.expires_at = time.time() - 10
    expired_content = ltm.recall("test-key")
    assert expired_content is None  # 过期后返回 None
    assert "test-key" not in ltm._entries

    # forget
    ltm.remember("forget-me", "data")
    ltm.forget("forget-me")
    assert "forget-me" not in ltm._entries


@pytest.mark.asyncio
@pytest.mark.integration
async def test_ltm_update_merges_fields(tmp_path):
    """LTM update 原地更新 content 和 category。"""
    store_dir = tmp_path / "ltm_update_dir"
    ltm = LongTermMemory(memory_dir=store_dir)

    ltm.remember("k", "old", category="misc", ttl=60)
    ltm.update("k", content="new", category="important")

    updated = ltm.recall("k")
    assert updated == "new"
    entry = ltm._entries["k"]
    assert entry.content == "new"
    assert entry.category == "important"
    assert entry.key == "k"  # key 不变


# ── MetricsCollector 端到端 ──────────────────────────────

@pytest.mark.asyncio
@pytest.mark.integration
async def test_metrics_collector_concurrent_records():
    """并发 record_llm_call 保持一致性。"""
    collector = MetricsCollector()

    async def record_n(n: int):
        for i in range(n):
            await collector.record_llm_call(latency_ms=i * 0.1, tokens=i)

    await asyncio.gather(record_n(50), record_n(50), record_n(50))

    snapshot = await collector.get_benchmark_snapshot()
    assert snapshot["llm_calls"] == 150


# ── Helpers ──────────────────────────────────────────────

class _StubLLM:
    def __init__(self, responses: list[dict]):
        self._responses = responses
        self.model = "stub"
        self._chat_calls: list[dict] = []

    async def chat(self, messages, system_prompt="", tools=None, temperature=0.1, max_tokens=4096, tool_choice="auto"):
        self._chat_calls.append({"messages": messages, "system_prompt": system_prompt})
        if not self._responses:
            return {"choices": [{"message": {"role": "assistant", "content": "no more responses"}}]}
        return self._responses.pop(0)


class _FailingTool:
    name = "fail_tool"
    description = "Always fails."
    requires_approval = False

    async def call(self, args: dict):
        from tools.base import ToolResult
        return ToolResult(success=False, data=None, error="intentional failure")

    def get_parameters_schema(self):
        return {"type": "object", "properties": {}, "required": []}

    def to_openai_schema(self):
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.get_parameters_schema(),
            }
        }


def _make_echo_tool():
    from tools.base import BaseTool, ToolResult

    class EchoTool(BaseTool):
        name = "echo"
        description = "Echo."

        async def call(self, args: dict) -> ToolResult:
            return ToolResult(success=True, data={"value": args.get("value", "")})

        def get_parameters_schema(self) -> dict:
            return {
                "type": "object",
                "properties": {"value": {"type": "string"}},
                "required": ["value"],
            }
    return EchoTool()


def _make_echo_registry():
    registry = ToolRegistry()
    registry.register(_make_echo_tool())
    return registry


def _make_failing_registry():
    registry = ToolRegistry()
    registry.register(_FailingTool())
    return registry


def _make_allow_all_permissions():
    engine = PermissionEngine()
    engine.add_rule("echo", Decision.ALLOW)
    engine.add_rule("fail_tool", Decision.ALLOW)
    return engine


def _make_tool_call_response(tool_name: str, args: dict, tool_call_id: str = "call_1") -> dict:
    return {
        "choices": [{
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": tool_call_id,
                    "type": "function",
                    "function": {
                        "name": tool_name,
                        "arguments": __import__("json").dumps(args),
                    },
                }],
            }
        }]
    }


def _make_text_response(text: str) -> dict:
    return {
        "choices": [{
            "finish_reason": "stop",
            "message": {
                "role": "assistant",
                "content": text,
            }
        }]
    }

from __future__ import annotations

import importlib
import pytest
from fastapi.testclient import TestClient

from agent_loop import AgentLoop, QueryConfig
from api.schemas import ChatRequest
from api.routes import create_router
from api.server import AgentService, create_app
from context_enricher import BusinessContextProvider, ContextEnricher, StaticContextProvider
from core.context import SessionContext
from core.llm import LLMClient, LLMError
from interrupts.interrupt import InterruptHandler
from interrupts.interrupt import InterruptType
from main import interactive_mode
from openai import APIConnectionError
from permissions.engine import Decision, PermissionEngine
from storage.sqlite_store import SqliteMessageStore
from tools.base import BaseTool, ToolResult
from tools.registry import ToolRegistry


class StubLLM:
    def __init__(self, responses: list[dict]):
        self._responses = responses
        self.model = "stub-model"
        self.system_prompts: list[str] = []

    async def chat(self, messages, system_prompt="", tools=None, temperature=0.1, max_tokens=4096, tool_choice="auto"):
        self.system_prompts.append(system_prompt)
        return self._responses.pop(0)


class RepeatingToolCallLLM:
    def __init__(
        self,
        tool_name: str,
        arguments: str,
        *,
        repeat_count: int = 20,
        final_content: str = "final",
        usage_total_tokens: int = 2,
    ):
        self.tool_name = tool_name
        self.arguments = arguments
        self.repeat_count = repeat_count
        self.final_content = final_content
        self.usage_total_tokens = usage_total_tokens
        self.model = "repeating-tool-model"
        self.calls: list[dict] = []

    async def chat(self, messages, system_prompt="", tools=None, temperature=0.1, max_tokens=4096, tool_choice="auto"):
        self.calls.append({"tool_choice": tool_choice, "tools": tools})
        if tools is None:
            return {
                "choices": [{"message": {"role": "assistant", "content": self.final_content}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": self.usage_total_tokens // 2,
                    "completion_tokens": self.usage_total_tokens - self.usage_total_tokens // 2,
                    "total_tokens": self.usage_total_tokens,
                },
            }
        if len(self.calls) <= self.repeat_count:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                build_tool_call(self.tool_name, self.arguments, f"call_{len(self.calls)}")
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {
                    "prompt_tokens": self.usage_total_tokens // 2,
                    "completion_tokens": self.usage_total_tokens - self.usage_total_tokens // 2,
                    "total_tokens": self.usage_total_tokens,
                },
            }
        return {
            "choices": [{"message": {"role": "assistant", "content": self.final_content}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": self.usage_total_tokens // 2,
                "completion_tokens": self.usage_total_tokens - self.usage_total_tokens // 2,
                "total_tokens": self.usage_total_tokens,
            },
        }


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


class FailingTool(BaseTool):
    name = "fail_tool"
    description = "Always fails."

    async def call(self, args: dict) -> ToolResult:
        return ToolResult(success=False, data=None, error="boom")

    def get_parameters_schema(self) -> dict:
        return {"type": "object", "properties": {}, "required": []}


class ClarifiableTool(BaseTool):
    name = "clarify_tool"
    description = "Succeeds after corrected arguments."

    async def call(self, args: dict) -> ToolResult:
        if args.get("value") != "fixed":
            return ToolResult(success=False, data=None, error="invalid value")
        return ToolResult(success=True, data={"value": args["value"]})

    def get_parameters_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {"value": {"type": "string"}},
            "required": ["value"],
        }


class DynamicContextProvider(BusinessContextProvider):
    async def get_context(self) -> dict[str, str]:
        return {"team": "platform", "priority": "high"}


def build_registry(*tools: BaseTool) -> ToolRegistry:
    registry = ToolRegistry()
    for tool in tools:
        registry.register(tool)
    return registry


def build_permissions(*allowed_names: str) -> PermissionEngine:
    engine = PermissionEngine()
    for name in allowed_names:
        engine.add_rule(name, Decision.ALLOW)
    return engine


def build_query_config() -> QueryConfig:
    return QueryConfig(cwd=".", system_prompt="test", max_turns=5, token_budget=1000)


def build_tool_call(tool_name: str, arguments: str, tool_call_id: str = "call_1") -> dict:
    return {
        "id": tool_call_id,
        "type": "function",
        "function": {"name": tool_name, "arguments": arguments},
    }


@pytest.mark.asyncio
async def test_agent_loop_emits_tool_results_and_done():
    llm = StubLLM(
        [
            {
                "choices": [
                    {
                        "message": {"role": "assistant", "tool_calls": [build_tool_call("echo", '{"value":"hello"}')]},
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
            {
                "choices": [{"message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
            },
        ]
    )
    loop = AgentLoop(
        config=build_query_config(),
        llm=llm,
        tools=build_registry(EchoTool()),
        permissions=build_permissions("echo"),
        ctx=SessionContext(session_id="s1", project_root=".", original_cwd="."),
    )

    events = [event async for event in loop.run("hi")]

    assert [event["type"] for event in events] == ["tool_results", "done"]
    tool_result = events[0]["results"][0]
    assert tool_result.tool_name == "echo"
    assert tool_result.success is True
    assert tool_result.data == {"value": "hello"}
    assert loop.messages[-2]["role"] == "tool"
    assert '"tool_name": "echo"' in loop.messages[-2]["content"]


@pytest.mark.asyncio
async def test_agent_loop_emits_interrupt_when_tool_fails():
    llm = StubLLM(
        [
            {
                "choices": [
                    {
                        "message": {"role": "assistant", "tool_calls": [build_tool_call("fail_tool", "{}")]},
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        ]
    )
    loop = AgentLoop(
        config=build_query_config(),
        llm=llm,
        tools=build_registry(FailingTool()),
        permissions=build_permissions("fail_tool"),
        ctx=SessionContext(session_id="s2", project_root=".", original_cwd="."),
    )

    events = [event async for event in loop.run("hi")]

    assert len(events) == 1
    assert events[0]["type"] == "interrupt"
    assert events[0]["interrupt"]["type"] == InterruptType.CLARIFICATION.value


@pytest.mark.asyncio
async def test_agent_loop_retries_failed_tool_after_clarification_in_same_run():
    llm = StubLLM(
        [
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [build_tool_call("clarify_tool", '{"value":"broken"}')],
                        },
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
        tools=build_registry(ClarifiableTool()),
        permissions=build_permissions("clarify_tool"),
        ctx=SessionContext(session_id="clarify-same-run", project_root=".", original_cwd="."),
    )

    generator = loop.run("hi")
    first_event = await generator.__anext__()

    assert first_event["type"] == "interrupt"
    assert first_event["interrupt"]["type"] == InterruptType.CLARIFICATION.value

    resolution = loop.resume_with_decision(
        first_event["interrupt"]["interrupt_id"],
        True,
        {"args": {"value": "fixed"}},
    )
    assert resolution["resolved"] is True

    remaining_events = [event async for event in generator]

    assert [event["type"] for event in remaining_events] == ["tool_results", "done"]
    assert remaining_events[0]["results"][0].success is True
    assert remaining_events[0]["results"][0].data == {"value": "fixed"}


@pytest.mark.asyncio
async def test_agent_loop_emits_error_when_max_turns_reached_before_completion():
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
            }
        ]
    )
    loop = AgentLoop(
        config=QueryConfig(cwd=".", system_prompt="test", max_turns=1, token_budget=1000),
        llm=llm,
        tools=build_registry(EchoTool()),
        permissions=build_permissions("echo"),
        ctx=SessionContext(session_id="max-turns", project_root=".", original_cwd="."),
    )

    events = [event async for event in loop.run("hi")]

    assert [event["type"] for event in events] == ["tool_results", "error"]
    assert "Max turns" in events[1]["message"]


@pytest.mark.asyncio
async def test_agent_loop_hard_stops_repeated_tool_calls_even_if_model_ignores_tool_choice():
    llm = RepeatingToolCallLLM("echo", '{"value":"hello"}', repeat_count=50, final_content="summary")
    loop = AgentLoop(
        config=QueryConfig(cwd=".", system_prompt="test", max_turns=100, token_budget=1000),
        llm=llm,
        tools=build_registry(EchoTool()),
        permissions=build_permissions("echo"),
        ctx=SessionContext(session_id="repeat-tools", project_root=".", original_cwd="."),
    )

    events = [event async for event in loop.run("hi")]
    tool_events = [event for event in events if event["type"] == "tool_results"]

    assert len(tool_events) == 10
    assert events[-1] == {"type": "done", "content": "summary"}
    assert llm.calls[-1]["tools"] is None


@pytest.mark.asyncio
async def test_agent_loop_summarizes_when_token_budget_is_exhausted_after_tool_results():
    llm = RepeatingToolCallLLM(
        "echo",
        '{"value":"hello"}',
        repeat_count=50,
        final_content="budget summary",
        usage_total_tokens=23,
    )
    loop = AgentLoop(
        config=QueryConfig(cwd=".", system_prompt="test", max_turns=100, token_budget=25),
        llm=llm,
        tools=build_registry(EchoTool()),
        permissions=build_permissions("echo"),
        ctx=SessionContext(session_id="budget-stop", project_root=".", original_cwd="."),
    )

    events = [event async for event in loop.run("read everything")]

    assert [event["type"] for event in events] == ["tool_results", "done"]
    assert events[-1]["content"] == "budget summary"
    assert llm.calls[-1]["tools"] is None


@pytest.mark.asyncio
async def test_agent_service_resumes_clarification_on_next_run():
    llm = StubLLM(
        [
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [build_tool_call("clarify_tool", '{"value":"broken"}')],
                        },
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
        tools=build_registry(ClarifiableTool()),
        permissions=build_permissions("clarify_tool"),
    )

    initial = await service.run("clarify-session", ChatRequest(prompt="hello"))
    pending = service.get_pending_interrupts("clarify-session")

    assert initial.success is False
    assert pending
    assert pending[0].type == InterruptType.CLARIFICATION

    resolved = service.resolve_interrupt(
        pending[0].interrupt_id,
        True,
        {"args": {"value": "fixed"}},
    )
    assert resolved["resolved"] is True

    resumed = await service.run("clarify-session", ChatRequest(prompt=""))

    assert resumed.success is True
    assert resumed.error == ""
    assert resumed.content == "done"
    assert resumed.tool_results[0]["data"] == {"value": "fixed"}


@pytest.mark.asyncio
async def test_agent_service_serializes_tool_results():
    llm = StubLLM(
        [
            {
                "choices": [
                    {
                        "message": {"role": "assistant", "tool_calls": [build_tool_call("echo", '{"value":"hello"}')]},
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
            {
                "choices": [{"message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
            },
        ]
    )
    service = AgentService(
        llm=llm,
        tools=build_registry(EchoTool()),
        permissions=build_permissions("echo"),
    )

    response = await service.run("session-1", ChatRequest(prompt="hello"))

    assert response.success is True
    assert response.content == "done"
    assert response.tool_results == [
        {
            "tool_name": "echo",
            "success": True,
            "data": {"value": "hello"},
            "error": None,
            "action_taken": "retry",
            "interrupt": None,
        }
    ]


@pytest.mark.asyncio
async def test_agent_service_accumulates_tool_results_across_multiple_turn_batches():
    llm = StubLLM(
        [
            {
                "choices": [
                    {
                        "message": {"role": "assistant", "tool_calls": [build_tool_call("echo", '{"value":"first"}')]},
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
            {
                "choices": [
                    {
                        "message": {"role": "assistant", "tool_calls": [build_tool_call("echo", '{"value":"second"}')]},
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
        permissions=build_permissions("echo"),
    )

    response = await service.run("session-multi-tool", ChatRequest(prompt="hello"))

    assert response.success is True
    assert [result["data"] for result in response.tool_results] == [
        {"value": "first"},
        {"value": "second"},
    ]


@pytest.mark.asyncio
async def test_agent_service_reports_actual_turns_for_multi_tool_batch():
    llm = StubLLM(
        [
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                build_tool_call("echo", '{"value":"a"}', tool_call_id="call_a"),
                                build_tool_call("echo", '{"value":"b"}', tool_call_id="call_b"),
                                build_tool_call("echo", '{"value":"c"}', tool_call_id="call_c"),
                            ],
                        },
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
        permissions=build_permissions("echo"),
    )

    response = await service.run("session-turn-count", ChatRequest(prompt="hello"))

    assert response.success is True
    assert response.turns == 2


@pytest.mark.asyncio
async def test_agent_service_get_session_info_hydrates_persisted_session(tmp_path):
    store = SqliteMessageStore(tmp_path / "messages.db")
    session_id = "persisted-session"
    await store.save(
        session_id,
        [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "world"},
        ],
    )

    service = AgentService(
        llm=StubLLM([]),
        tools=build_registry(EchoTool()),
        permissions=build_permissions("echo"),
        message_store=store,
    )

    info = await service.get_session_info(session_id)

    assert info is not None
    assert info.session_id == session_id
    assert info.message_count == 2


@pytest.mark.asyncio
async def test_agent_service_lists_sessions_by_recent_activity(tmp_path):
    store = SqliteMessageStore(tmp_path / "messages.db")
    service = AgentService(
        llm=StubLLM(
            [
                {
                    "choices": [{"message": {"role": "assistant", "content": "first"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                },
                {
                    "choices": [{"message": {"role": "assistant", "content": "second"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                },
            ]
        ),
        tools=build_registry(EchoTool()),
        permissions=build_permissions("echo"),
        message_store=store,
    )

    await service.run("z_old", ChatRequest(prompt="first"))
    await service.run("a_new", ChatRequest(prompt="second"))

    sessions = await service.list_sessions()

    assert sessions[:2] == ["a_new", "z_old"]


@pytest.mark.asyncio
async def test_agent_service_updates_existing_session_context_and_prompt():
    llm = StubLLM(
        [
            {
                "choices": [{"message": {"role": "assistant", "content": "first"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
            {
                "choices": [{"message": {"role": "assistant", "content": "second"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        ]
    )
    service = AgentService(
        llm=llm,
        tools=build_registry(EchoTool()),
        permissions=build_permissions("echo"),
    )

    await service.run(
        "session-update",
        ChatRequest(prompt="hello", system_prompt="prompt-1", context={"repo": "alpha"}),
    )
    await service.run(
        "session-update",
        ChatRequest(prompt="again", system_prompt="prompt-2", context={"ticket": "42"}),
    )

    assert llm.system_prompts == ["prompt-1", "prompt-2"]
    assert service._sessions["session-update"].business_context == {"repo": "alpha", "ticket": "42"}


@pytest.mark.asyncio
async def test_agent_service_preserves_existing_max_turns_when_not_overridden():
    service = AgentService(
        llm=StubLLM(
            [
                {
                    "choices": [{"message": {"role": "assistant", "content": "first"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                },
                {
                    "choices": [{"message": {"role": "assistant", "content": "second"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                },
            ]
        ),
        tools=build_registry(EchoTool()),
        permissions=build_permissions("echo"),
    )

    await service.run("session-turns", ChatRequest(prompt="hello", max_turns=7))
    await service.run("session-turns", ChatRequest(prompt="again"))

    assert service._loops["session-turns"].config.max_turns == 7


@pytest.mark.asyncio
async def test_agent_service_allows_explicit_reset_of_max_turns_to_default():
    service = AgentService(
        llm=StubLLM(
            [
                {
                    "choices": [{"message": {"role": "assistant", "content": "first"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                },
                {
                    "choices": [{"message": {"role": "assistant", "content": "second"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                },
            ]
        ),
        tools=build_registry(EchoTool()),
        permissions=build_permissions("echo"),
    )

    await service.run("session-turns-reset", ChatRequest(prompt="hello", max_turns=7))
    await service.run("session-turns-reset", ChatRequest(prompt="again", max_turns=50))

    assert service._loops["session-turns-reset"].config.max_turns == 50


@pytest.mark.asyncio
async def test_agent_service_delete_session_clears_pending_interrupts():
    service = AgentService(
        llm=StubLLM(
            [
                {
                    "choices": [
                        {
                            "message": {"role": "assistant", "tool_calls": [build_tool_call("echo", '{"value":"x"}')]},
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                }
            ]
        ),
        tools=build_registry(EchoTool()),
        permissions=PermissionEngine(),
    )

    response = await service.run("session-delete", ChatRequest(prompt="hello"))

    assert response.success is False
    assert service.get_pending_interrupts("session-delete")

    await service.delete_session("session-delete")

    assert service.get_pending_interrupts("session-delete") == []
    assert await service.get_session_info("session-delete") is None


@pytest.mark.asyncio
async def test_agent_loop_keeps_message_history_between_runs():
    llm = StubLLM(
        [
            {
                "choices": [{"message": {"role": "assistant", "content": "first"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
            {
                "choices": [{"message": {"role": "assistant", "content": "second"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        ]
    )
    loop = AgentLoop(
        config=build_query_config(),
        llm=llm,
        tools=build_registry(EchoTool()),
        permissions=build_permissions("echo"),
        ctx=SessionContext(session_id="history", project_root=".", original_cwd="."),
    )

    _ = [event async for event in loop.run("first prompt")]
    _ = [event async for event in loop.run("second prompt")]

    user_messages = [message["content"] for message in loop.messages if message["role"] == "user"]
    assert user_messages == ["first prompt", "second prompt"]


@pytest.mark.asyncio
async def test_agent_loop_injects_static_context_into_system_prompt():
    llm = StubLLM(
        [
            {
                "choices": [{"message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }
        ]
    )
    enricher = ContextEnricher().add_provider(StaticContextProvider({"repo": "agent-core"}))
    loop = AgentLoop(
        config=build_query_config(),
        llm=llm,
        tools=build_registry(EchoTool()),
        permissions=build_permissions("echo"),
        ctx=SessionContext(session_id="ctx-static", project_root=".", original_cwd="."),
        context_enricher=enricher,
    )

    _ = [event async for event in loop.run("hi")]

    assert "repo: agent-core" in llm.system_prompts[0]


@pytest.mark.asyncio
async def test_agent_loop_injects_dynamic_context_provider_into_system_prompt():
    llm = StubLLM(
        [
            {
                "choices": [{"message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }
        ]
    )
    enricher = ContextEnricher().add_provider(DynamicContextProvider())
    loop = AgentLoop(
        config=build_query_config(),
        llm=llm,
        tools=build_registry(EchoTool()),
        permissions=build_permissions("echo"),
        ctx=SessionContext(session_id="ctx-dynamic", project_root=".", original_cwd="."),
        context_enricher=enricher,
    )

    _ = [event async for event in loop.run("hi")]

    assert "team: platform" in llm.system_prompts[0]
    assert "priority: high" in llm.system_prompts[0]


def test_api_interrupt_resolution_clears_pending_interrupt():
    interrupt_handler = InterruptHandler()
    service = AgentService(
        llm=StubLLM([]),
        tools=build_registry(EchoTool()),
        permissions=build_permissions("echo"),
        interrupt_handler=interrupt_handler,
    )
    app = create_app(
        llm=service.llm,
        tools=service.tools,
        permissions=service.permissions,
        interrupt_handler=interrupt_handler,
    )
    client = TestClient(app)

    interrupt = interrupt_handler.create(
        InterruptType.PERMISSION_ASK,
        tool_name="echo",
        args={"value": "x"},
        message="Allow echo?",
        session_id="session-1",
    )

    listed = client.get("/api/v1/interrupts", params={"session_id": "session-1"})
    assert listed.status_code == 200
    assert listed.json()["interrupts"][0]["interrupt_id"] == interrupt.interrupt_id

    listed_by_path = client.get("/api/v1/interrupts/session-1")
    assert listed_by_path.status_code == 200
    assert listed_by_path.json()["interrupts"][0]["interrupt_id"] == interrupt.interrupt_id

    resolved = client.post(
        f"/api/v1/interrupts/{interrupt.interrupt_id}/resolve",
        json={"decision": True, "data": {"approved": True}},
    )
    assert resolved.status_code == 200
    assert resolved.json()["resolved"] is True

    listed_after = client.get("/api/v1/interrupts", params={"session_id": "session-1"})
    assert listed_after.status_code == 200
    assert listed_after.json()["interrupts"] == []


def test_api_chat_rejects_stream_flag_on_non_stream_endpoint():
    service = AgentService(
        llm=StubLLM([]),
        tools=build_registry(EchoTool()),
        permissions=build_permissions("echo"),
    )
    app = create_app(
        llm=service.llm,
        tools=service.tools,
        permissions=service.permissions,
    )
    client = TestClient(app)

    response = client.post("/api/v1/chat", json={"prompt": "hello", "stream": True})

    assert response.status_code == 400
    assert "chat/stream" in response.json()["detail"]


def test_api_chat_rejects_empty_prompt_without_resumable_session():
    app = create_app(
        llm=StubLLM([]),
        tools=build_registry(EchoTool()),
        permissions=build_permissions("echo"),
    )
    client = TestClient(app)

    response = client.post("/api/v1/chat", json={"prompt": ""})

    assert response.status_code == 400
    assert response.json()["detail"] == "Prompt is required to start a new run"


def test_api_chat_returns_500_when_service_raises():
    from fastapi import FastAPI

    class BrokenService:
        model = "broken"

        async def run(self, session_id, req):
            raise RuntimeError("boom")

        async def get_session_info(self, session_id):
            return None

        async def delete_session(self, session_id):
            return None

        async def list_sessions(self, limit=50):
            return []

        def get_pending_interrupts(self, session_id=""):
            return []

        def resolve_interrupt(self, interrupt_id, decision, data=None):
            return {"resolved": False}

    router_app = FastAPI()
    router_app.include_router(create_router(BrokenService()), prefix="/api/v1")
    client = TestClient(router_app)

    response = client.post("/api/v1/chat", json={"prompt": "hello"})

    assert response.status_code == 500
    assert response.json()["detail"] == "boom"


def test_api_chat_stream_emits_session_started_event_for_new_session():
    app = create_app(
        llm=StubLLM(
            [
                {
                    "choices": [{"message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                }
            ]
        ),
        tools=build_registry(EchoTool()),
        permissions=build_permissions("echo"),
    )
    client = TestClient(app)

    with client.stream("POST", "/api/v1/chat/stream", json={"prompt": "hello"}) as response:
        body = "".join(chunk.decode() if isinstance(chunk, bytes) else chunk for chunk in response.iter_text())

    assert response.status_code == 200
    assert '"type": "session_started"' in body
    assert '"session_id": "' in body


def test_api_chat_stream_rejects_empty_prompt_without_resumable_session():
    app = create_app(
        llm=StubLLM([]),
        tools=build_registry(EchoTool()),
        permissions=build_permissions("echo"),
    )
    client = TestClient(app)

    response = client.post("/api/v1/chat/stream", json={"prompt": ""})

    assert response.status_code == 400
    assert response.json()["detail"] == "Prompt is required to start a new run"


def test_server_launcher_passes_sqlite_store_when_enabled(monkeypatch):
    server_launcher = importlib.import_module("server_launcher")
    captured: dict[str, object] = {}

    class DummyLLM:
        def __init__(self, cache=None, **kwargs):
            self.model = "dummy"

    monkeypatch.setattr(server_launcher, "LLMClient", DummyLLM)
    # Config.from_env 内部调用 load_dotenv，避免 .env 文件干扰
    import config
    monkeypatch.setattr(config, "load_dotenv", lambda: None)

    def fake_create_app(llm, tools, permissions, **kwargs):
        captured["kwargs"] = kwargs
        return object()

    monkeypatch.setattr(server_launcher, "create_app", fake_create_app)

    class DummyUvicorn:
        @staticmethod
        def run(app, host, port, reload):
            captured["run"] = {
                "app": app,
                "host": host,
                "port": port,
                "reload": reload,
            }

    import sys

    monkeypatch.setitem(sys.modules, "uvicorn", DummyUvicorn)
    monkeypatch.setattr(
        sys,
        "argv",
        ["server_launcher.py", "--enable-sqlite", "--host", "127.0.0.1", "--port", "9000"],
    )

    server_launcher.main()

    assert isinstance(captured["kwargs"]["message_store"], SqliteMessageStore)
    assert captured["run"]["host"] == "127.0.0.1"
    assert captured["run"]["port"] == 9000


@pytest.mark.asyncio
async def test_interactive_mode_does_not_abort_when_ctrl_c_happens_at_prompt(monkeypatch, capsys):
    class FakeAgent:
        def __init__(self):
            self.abort_calls = 0
            self.run_inputs: list[str] = []

        def abort(self):
            self.abort_calls += 1

        async def run(self, prompt: str):
            self.run_inputs.append(prompt)
            yield {"type": "done", "content": f"ok:{prompt}"}

    agent = FakeAgent()
    inputs = iter([KeyboardInterrupt(), "hello", "exit"])

    def fake_input(_prompt: str = ""):
        value = next(inputs)
        if isinstance(value, BaseException):
            raise value
        return value

    monkeypatch.setattr("builtins.input", fake_input)

    await interactive_mode(agent)

    assert agent.abort_calls == 0
    assert agent.run_inputs == ["hello"]
    assert "ok:hello" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_agent_loop_handles_malformed_tool_call_json():
    """LLM returns broken JSON in tool call arguments → denied, task continues."""
    llm = StubLLM(
        [
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                build_tool_call("echo", '{"value": "hello"'),
                            ],
                        },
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
        permissions=build_permissions("echo"),
        ctx=SessionContext(session_id="malformed-json", project_root=".", original_cwd="."),
    )

    events = [event async for event in loop.run("hi")]

    assert events[0]["type"] == "tool_results"
    assert events[0]["results"][0].success is False
    assert "Invalid tool call arguments" in events[0]["results"][0].error
    assert events[1] == {"type": "done", "content": "done"}


@pytest.mark.asyncio
async def test_agent_loop_handles_missing_arguments_key():
    """LLM returns tool call without arguments field → denied, task continues."""
    llm = StubLLM(
        [
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "call_missing",
                                    "type": "function",
                                    "function": {"name": "echo"},
                                    # no "arguments" key
                                },
                            ],
                        },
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
        permissions=build_permissions("echo"),
        ctx=SessionContext(session_id="missing-args", project_root=".", original_cwd="."),
    )

    events = [event async for event in loop.run("hi")]

    assert events[0]["type"] == "tool_results"
    assert events[0]["results"][0].success is False
    assert "Invalid tool call arguments" in events[0]["results"][0].error
    assert events[1] == {"type": "done", "content": "done"}


@pytest.mark.asyncio
async def test_agent_loop_handles_multiple_tool_calls_one_malformed():
    """One broken tool call in a batch → only that one denied, others proceed."""
    llm = StubLLM(
        [
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                build_tool_call("echo", '{"value": "good"}', tool_call_id="call_good"),
                                build_tool_call("echo", '{broken', tool_call_id="call_bad"),
                            ],
                        },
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
        permissions=build_permissions("echo"),
        ctx=SessionContext(session_id="mixed-batch", project_root=".", original_cwd="."),
    )

    events = [event async for event in loop.run("hi")]

    assert events[0]["type"] == "tool_results"
    results = events[0]["results"]
    good = [r for r in results if r.success is True]
    bad = [r for r in results if r.success is False]
    assert len(good) == 1
    assert len(bad) == 1
    assert "Invalid tool call arguments" in bad[0].error
    assert events[1] == {"type": "done", "content": "done"}


# ---------------------------------------------------------------------------
# P0-1: Orchestrator 路由测试
# ---------------------------------------------------------------------------

class StubOrchestrator:
    """Mock MultiAgentOrchestrator，返回预设 CollaborationResult。"""

    def __init__(self, success: bool = True, final_answer: str = "orchestrated"):
        self._success = success
        self._final_answer = final_answer

    async def run(self, task_description: str, context: dict | None = None):
        from dataclasses import dataclass, field as dc_field

        @dataclass
        class FakeCollabResult:
            task_id: str = "fake-id"
            success: bool = True
            sub_tasks: list = dc_field(default_factory=list)
            final_answer: str = ""
            agent_outputs: dict = dc_field(default_factory=dict)
            errors: list = dc_field(default_factory=list)
            total_turns: int = 0
            total_tokens: int = 0

        return FakeCollabResult(success=self._success, final_answer=self._final_answer)


@pytest.mark.asyncio
async def test_orchestrator_routing_complex_delegates():
    """复杂度为 complex 时委托给 orchestrator，不进入 while 循环。"""
    # StubLLM：第一次调用给 _assess_complexity 返回 "complex"
    # 但实际上 _assess_complexity 也会调用 llm.chat，返回含 "complex" 的内容
    llm = StubLLM([
        {
            "choices": [{"message": {"content": "complex"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
        },
    ])
    orchestrator = StubOrchestrator(success=True, final_answer="orchestrated result")
    loop = AgentLoop(
        config=build_query_config(),
        llm=llm,
        tools=build_registry(EchoTool()),
        permissions=build_permissions("echo"),
        ctx=SessionContext(session_id="orch-complex", project_root=".", original_cwd="."),
        orchestrator=orchestrator,
    )

    events = [event async for event in loop.run("run a complex multi-step workflow")]

    assert len(events) == 1
    assert events[0]["type"] == "done"
    assert "orchestrated result" in events[0]["content"]


@pytest.mark.asyncio
async def test_orchestrator_routing_simple_goes_normal_loop():
    """复杂度为 simple 时跳过 orchestrator，正常进入 while 循环。"""
    llm = StubLLM([
        {
            "choices": [{"message": {"content": "simple"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
        },
        {
            "choices": [{"message": {"content": "done"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        },
    ])
    orchestrator = StubOrchestrator(success=True, final_answer="should not be used")
    loop = AgentLoop(
        config=build_query_config(),
        llm=llm,
        tools=build_registry(EchoTool()),
        permissions=build_permissions("echo"),
        ctx=SessionContext(session_id="orch-simple", project_root=".", original_cwd="."),
        orchestrator=orchestrator,
    )

    events = [event async for event in loop.run("hello")]

    assert events[-1]["type"] == "done"
    assert events[-1]["content"] == "done"
    # 确保走了正常循环（内容来自正常 LLM 调用，而非 orchestrator）
    assert "orchestrated" not in events[-1]["content"]


# ---------------------------------------------------------------------------
# P0-2: Skills 注入测试
# ---------------------------------------------------------------------------

class StubSkillOrchestrator:
    """Mock SkillOrchestrator，返回预设技能名和执行结果。"""

    def __init__(self, skill_names: list[str] | None = None, outputs: dict | None = None):
        self._skill_names = skill_names or []
        self._outputs = outputs or {}

    async def select_by_llm(self, task: str, context: str = ""):
        return self._skill_names

    def execute_chain(self, skill_names: list[str], input_data: dict):
        return self._outputs


@pytest.mark.asyncio
async def test_skills_injected_into_system_prompt():
    """验证技能选择和执行结果被注入 system_prompt。"""
    llm = StubLLM([
        {
            "choices": [{"message": {"content": "done"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        },
    ])
    skill_orch = StubSkillOrchestrator(
        skill_names=["search_web"],
        outputs={"search_web": {"step_1": "found 3 results"}},
    )
    loop = AgentLoop(
        config=build_query_config(),
        llm=llm,
        tools=build_registry(EchoTool()),
        permissions=build_permissions("echo"),
        ctx=SessionContext(session_id="skills-test", project_root=".", original_cwd="."),
        skill_orchestrator=skill_orch,
    )

    events = [event async for event in loop.run("search for something")]

    captured = llm.system_prompts[0]
    assert "[可用技能结果]" in captured
    assert "found 3 results" in captured
    assert events[-1]["type"] == "done"


# ---------------------------------------------------------------------------
# P0-3: LearningLoop 接入测试
# ---------------------------------------------------------------------------

class StubLearningLoop:
    """Mock LearningLoop，记录 reflect() 调用参数。"""

    def __init__(self):
        self.reflect_calls: list[dict] = []

    async def reflect(self, task: str, result: dict, success: bool, llm):
        self.reflect_calls.append({
            "task": task,
            "result": result,
            "success": success,
        })
        return None

    # dummy attrs to satisfy LearningLoop interface
    skills_dir = None
    skills = {}
    match = None
    register = None
    extract = None
    record = None


@pytest.mark.asyncio
async def test_learning_loop_triggered_on_success():
    """验证 AgentLoop 成功结束时触发 LearningLoop.reflect()。"""
    llm = StubLLM([
        {
            "choices": [{"message": {"content": "final output"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        },
    ])
    learning = StubLearningLoop()
    loop = AgentLoop(
        config=build_query_config(),
        llm=llm,
        tools=build_registry(EchoTool()),
        permissions=build_permissions("echo"),
        ctx=SessionContext(session_id="learn-test", project_root=".", original_cwd="."),
        learning_loop=learning,
    )

    events = [event async for event in loop.run("learn this")]

    assert events[-1]["type"] == "done"
    assert len(learning.reflect_calls) == 1
    call = learning.reflect_calls[0]
    assert call["task"] == "learn this"
    assert call["success"] is True
    assert "output" in call["result"]


# ---------------------------------------------------------------------------
# P0-4: LLM 降级测试
# ---------------------------------------------------------------------------

def test_llm_fallback_model_from_constructor(monkeypatch):
    """验证 fallback_model 参数被正确存储。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    client = LLMClient(max_retries=1, fallback_model="fallback-model")
    assert client.fallback_model == "fallback-model"


def test_llm_fallback_model_from_env(monkeypatch):
    """验证 LLM_FALLBACK_MODEL 环境变量自动生效。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_FALLBACK_MODEL", "env-fallback")
    client = LLMClient(max_retries=1)
    assert client.fallback_model == "env-fallback"


def test_llm_fallback_model_constructor_overrides_env(monkeypatch):
    """验证构造参数优先于环境变量。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_FALLBACK_MODEL", "env-fallback")
    client = LLMClient(max_retries=1, fallback_model="arg-fallback")
    assert client.fallback_model == "arg-fallback"


@pytest.mark.asyncio
async def test_llm_fallback_switches_model_on_failure(monkeypatch):
    """验证主模型全部重试失败后自动切换到 fallback 模型。"""
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    client = LLMClient(max_retries=1, fallback_model="fallback-model")

    original_model = client.model
    model_sequence = []

    async def fake_create(**kwargs):
        model_sequence.append(client.model)
        raise APIConnectionError(message="connection refused", request=None)

    monkeypatch.setattr(client.client.chat.completions, "create", fake_create)

    # Fallback 也会失败（同样的 mock），但至少验证了 model 切换
    try:
        await client.chat(messages=[{"role": "user", "content": "hello"}])
    except LLMError:
        pass

    # 验证 model 被临时切换到 fallback 然后恢复
    assert len(model_sequence) == 2
    assert model_sequence[0] == original_model   # 第一次调用使用主模型
    assert model_sequence[1] == "fallback-model"  # 第二次调用使用 fallback
    assert client.model == original_model          # 最终恢复主模型


# ---------------------------------------------------------------------------
# G0-1: OutputSanitizer 输出安全过滤测试
# ---------------------------------------------------------------------------

def test_output_sanitizer_noop_passthrough():
    """NoOpSanitizer 不做任何过滤，原样返回。"""
    from safety.output_sanitizer import NoOpSanitizer

    sanitizer = NoOpSanitizer()
    text = "<script>alert('xss')</script>"
    assert sanitizer.sanitize(text) == text


def test_output_sanitizer_basic_regex_blocks_xss_and_masks_keys():
    """BasicRegexSanitizer 拦截 XSS 标签、掩码 API key 和 JWT。"""
    from safety.output_sanitizer import BasicRegexSanitizer

    sanitizer = BasicRegexSanitizer()

    # XSS 标签脱敏
    result = sanitizer.sanitize("<script>alert(1)</script>")
    assert "<script" not in result or "&lt;script" in result
    assert "检测到潜在 XSS 内容" in result

    # 危险命令警告
    result = sanitizer.sanitize("sudo rm -rf /")
    assert "[安全提示]" in result

    # API Key 掩码
    result = sanitizer.sanitize("My key is sk-abc123def4567890ghijklmn")
    assert "sk-" not in result.split("***MASKED_API_KEY***")[-1]
    assert "***MASKED_API_KEY***" in result

    # JWT 掩码
    result = sanitizer.sanitize("Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsRmg")
    assert "***MASKED_TOKEN***" in result

    # 正常文本不受影响
    assert sanitizer.sanitize("Hello world") == "Hello world"


def test_output_sanitizer_agent_loop_integration():
    """验证 AgentLoop 构造时接受 output_sanitizer 参数且默认为 NoOpSanitizer。"""
    from agent_loop import AgentLoop, QueryConfig
    from core.context import SessionContext
    from safety.output_sanitizer import BasicRegexSanitizer
    from tools.registry import ToolRegistry

    loop = AgentLoop(
        config=QueryConfig(cwd="."),
        llm=object(),           # type: ignore[arg-type]
        tools=ToolRegistry(),
        permissions=object(),   # type: ignore[arg-type]
        ctx=SessionContext(session_id="test", project_root=".", original_cwd="."),
    )
    # 默认 NoOpSanitizer
    assert loop._sanitize("<script>x</script>") == "<script>x</script>"

    # 显式注入 BasicRegexSanitizer
    loop2 = AgentLoop(
        config=QueryConfig(cwd="."),
        llm=object(),           # type: ignore[arg-type]
        tools=ToolRegistry(),
        permissions=object(),   # type: ignore[arg-type]
        ctx=SessionContext(session_id="test2", project_root=".", original_cwd="."),
        output_sanitizer=BasicRegexSanitizer(),
    )
    result = loop2._sanitize("<script>alert(1)</script>")
    assert "<script" not in result or "&lt;script" in result

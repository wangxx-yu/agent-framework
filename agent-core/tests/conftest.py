"""pytest 共享 fixtures —— 减少各测试文件之间的样板代码。"""

from __future__ import annotations

import pytest
from pathlib import Path

from config import Config
from core.context import SessionContext
from monitoring import Monitor
from permissions.engine import Decision, PermissionEngine
from tools.base import BaseTool, ToolResult
from tools.registry import ToolRegistry


# ── Dummy LLM ────────────────────────────────────────────

class DummyLLM:
    """用于冒烟测试的 LLM 桩，返回预置响应。"""

    def __init__(self, responses: list[dict] | None = None):
        self._responses = responses or []
        self.model = "dummy-model"
        self.system_prompts: list[str] = []

    async def chat(self, messages, system_prompt="", tools=None, temperature=0.1, max_tokens=4096, tool_choice="auto"):
        self.system_prompts.append(system_prompt)
        if not self._responses:
            return {"choices": [{"message": {"role": "assistant", "content": "done"}}]}
        return self._responses.pop(0)


# ── Dummy Tools ──────────────────────────────────────────

class EchoTool(BaseTool):
    name = "echo"
    description = "Echo a value."

    async def call(self, args: dict) -> ToolResult:
        return ToolResult(success=True, data={"value": args.get("value", "")})

    def get_parameters_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {"value": {"type": "string"}},
            "required": ["value"],
        }


class FileReadTool(BaseTool):
    name = "file_read"
    description = "Read a file."

    def __init__(self, root_dir: str = ""):
        self.root_dir = Path(root_dir) if root_dir else Path.cwd()

    async def call(self, args: dict) -> ToolResult:
        return ToolResult(success=True, data={"content": "mock content"})

    def get_parameters_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        }


# ── Fixtures ─────────────────────────────────────────────

@pytest.fixture
def make_tool_registry():
    """返回一个预填充 EchoTool + FileReadTool 的 ToolRegistry。"""
    def _make() -> ToolRegistry:
        registry = ToolRegistry()
        registry.register(EchoTool())
        registry.register(FileReadTool())
        return registry
    return _make


@pytest.fixture
def make_config(monkeypatch):
    """返回已设置必要环境变量的 Config。"""
    def _make(**overrides) -> Config:
        monkeypatch.setenv("LLM_API_KEY", "sk-test")
        monkeypatch.setenv("LLM_MODEL", "test-model")
        monkeypatch.setenv("MAX_TURNS", "10")
        return Config.from_env(override=overrides)
    return _make


@pytest.fixture
def make_session_context():
    """返回一个默认 SessionContext。"""
    def _make(session_id: str = "test-session") -> SessionContext:
        return SessionContext(
            session_id=session_id,
            project_root=str(Path.cwd()),
            original_cwd=str(Path.cwd()),
        )
    return _make


@pytest.fixture
def make_permission_engine():
    """返回一个宽松的 PermissionEngine。"""
    def _make() -> PermissionEngine:
        engine = PermissionEngine()
        engine.add_rule("echo", Decision.ALLOW)
        engine.add_rule("file_read", Decision.ALLOW)
        engine.add_rule("bash", Decision.ALLOW)
        return engine
    return _make


@pytest.fixture
def dummy_llm():
    """返回一个默认 DummyLLM。"""
    return DummyLLM()


@pytest.fixture
def dummy_monitor():
    """返回一个 Monitor 实例。"""
    return Monitor()

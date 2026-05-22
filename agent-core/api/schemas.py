## 文件职责：API 请求/响应 Pydantic 模型定义

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

DEFAULT_SYSTEM_PROMPT = "You are a helpful coding assistant."
DEFAULT_MAX_TURNS = 50


@dataclass
class ChatRequest:
    prompt: str
    session_id: Optional[str] = None
    system_prompt: Optional[str] = None
    max_turns: Optional[int] = None
    stream: bool = False
    context: Optional[Dict[str, Any]] = None


@dataclass
class ChatResponse:
    session_id: str
    success: bool
    content: str = ""
    error: str = ""
    turns: int = 0
    tokens: int = 0
    tool_results: List[dict] = field(default_factory=list)


@dataclass
class ToolResult:
    tool_name: str
    success: bool
    data: Any = None
    error: str = ""


@dataclass
class InterruptResponse:
    interrupt_id: str
    type: str
    tool_name: str
    message: str
    session_id: str
    resolved: bool = False


@dataclass
class InterruptDecision:
    decision: bool
    data: Dict[str, Any] = field(default_factory=dict)


@dataclass
class HealthResponse:
    status: str = "ok"
    model: str = ""
    uptime_seconds: float = 0


@dataclass
class MetricsResponse:
    uptime_seconds: float = 0
    total_tasks: int = 0
    success_count: int = 0
    failure_count: int = 0
    success_rate: float = 0.0
    avg_turns_per_task: float = 0.0
    avg_tokens_per_task: float = 0.0
    total_tokens: int = 0
    circuit_breaker_trips: int = 0


@dataclass
class ErrorResponse:
    error: str
    detail: str = ""


@dataclass
class SessionInfo:
    session_id: str
    message_count: int
    token_usage: Dict[str, int] = field(default_factory=dict)
    has_pending_interrupts: bool = False
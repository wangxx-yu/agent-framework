from __future__ import annotations

## 文件职责：消息管道数据类型定义

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class Message:
    role: str
    content: str | None = None
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None


@dataclass
class StreamEvent:
    type: str
    content: str = ""
    results: list = field(default_factory=list)
    message: str = ""
    remaining: int = 0
    data: dict | None = None

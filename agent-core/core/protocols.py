"""框架核心协议 —— 依赖倒置边界，用于解耦具体实现。"""

## 文件职责：核心协议定义：LLMProvider、ToolExecutor 等抽象接口
from __future__ import annotations

from typing import Any, Protocol


class LLMProvider(Protocol):
    """LLM 提供者协议。MultiAgentOrchestrator 依赖此协议而非 LLMClient 具体类。"""

    async def chat(
        self,
        messages: list[dict],
        system_prompt: str = "",
        tools: list[dict] | None = None,
    ) -> dict:
        ...


class ToolExecutionPolicy(Protocol):
    """工具执行策略协议。AgentLoop 依赖此协议而非 FallbackStrategy 具体类。"""

    async def execute(
        self,
        action: Any,
        tool_name: str = "",
        human_callback: Any = None,
    ) -> Any:
        ...
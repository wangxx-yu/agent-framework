"""上下文隔离 —— 每个Agent独立的消息历史和上下文，互不污染"""

## 文件职责：上下文隔离管理：每个 Agent 独立的消息历史和共享知识注入
from __future__ import annotations

from dataclasses import dataclass, field

from multi_agent.message_bus import InMemoryMessageBus, MessageBus
from multi_agent.types import AgentDescriptor


@dataclass
class IsolatedContext:
    """单个Agent的隔离上下文"""

    agent_name: str
    messages: list[dict] = field(default_factory=list)
    shared_knowledge: list[str] = field(default_factory=list)
    private_context: dict = field(default_factory=dict)

    def add_message(self, role: str, content: str):
        self.messages.append({"role": role, "content": content})

    def inject_knowledge(self, snippet: str):
        self.shared_knowledge.append(snippet)

    async def _on_message_received(self, payload: dict) -> None:
        """MessageBus 回调入口：将消息 payload 注入 shared_knowledge。

        协议约定 payload 必须包含 ``content`` 字段，可选 ``type`` 标识消息类型。
        """
        content = payload.get("content", "")
        if content:
            self.inject_knowledge(content)

    @property
    def token_estimate(self) -> int:
        return sum(len(str(m)) for m in self.messages) // 3


class ContextIsolationManager:
    """管理多个Agent的隔离上下文。

    通信职责（share / broadcast）已迁移至 MessageBus，由上游直接调用。
    本类仅保留上下文管理职责（create_context / get / merge_to_coordinator）。
    """

    def __init__(self, *, message_bus: MessageBus | None = None):
        self._contexts: dict[str, IsolatedContext] = {}
        self._bus = message_bus or InMemoryMessageBus()

    def create_context(self, agent: AgentDescriptor) -> IsolatedContext:
        ctx = IsolatedContext(agent_name=agent.name)
        ctx.add_message("system", agent.system_prompt)
        self._contexts[agent.name] = ctx
        # 自动注册 pub/sub callback，将消息注入到 shared_knowledge
        self._bus.subscribe(agent.name, ctx._on_message_received)
        return ctx

    def get(self, agent_name: str) -> IsolatedContext | None:
        return self._contexts.get(agent_name)

    def merge_to_coordinator(self, coordinator_name: str) -> str:
        """将所有Agent的输出合并给协调者"""
        parts = []
        for name, ctx in self._contexts.items():
            if name == coordinator_name:
                continue
            parts.append(f"## {name} 的输出")
            for msg in ctx.messages[-5:]:
                if msg["role"] == "assistant" and msg.get("content"):
                    parts.append(msg["content"][:500])
        return "\n\n".join(parts)

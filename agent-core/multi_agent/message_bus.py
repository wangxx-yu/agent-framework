"""Agent 间消息总线抽象。"""

## 文件职责：Agent 间消息总线抽象：P2P send、广播 broadcast、Pub/Sub subscribe

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from typing import Awaitable, Callable


class MessageBus(ABC):
    """Agent 间消息总线抽象。仅定义通信契约，不涉及上下文管理。

    通信行为归纳为三种模式：
        - P2P:    send(sender, recipient, payload)
        - 广播:    broadcast(sender, payload, exclude)
        - Pub/Sub: subscribe(name, callback) / unsubscribe(name)

    send/broadcast 采用 fire-and-forget 语义：不因接收方异常而阻塞发送方。
    """

    @abstractmethod
    async def send(self, sender: str, recipient: str, payload: dict) -> None:
        """P2P：sender 向 recipient 发送消息。

        Args:
            sender:    发送方 Agent 名称。
            recipient: 接收方 Agent 名称。
            payload:   消息体，约定使用可 JSON 序列化的 dict。
        """
        ...

    @abstractmethod
    async def broadcast(self, sender: str, payload: dict, *, exclude: str | None = None) -> None:
        """广播：sender 向所有已注册 Agent 发送消息。

        Args:
            sender:  发送方 Agent 名称。
            payload: 消息体。
            exclude: 可选，排除的 Agent 名称（通常用于排除 sender 自身）。
        """
        ...

    @abstractmethod
    def subscribe(self, agent_name: str, callback: Callable[[dict], Awaitable[None]]) -> None:
        """Pub/Sub：注册 agent_name 的消息回调。

        每个 Agent 最多持有一个 callback。多次 subscribe 会覆盖。

        Args:
            agent_name: Agent 名称。
            callback:   异步回调，接收 payload dict，无返回值。
        """
        ...

    @abstractmethod
    def unsubscribe(self, agent_name: str) -> None:
        """取消 agent_name 的订阅。幂等操作。"""
        ...


class InMemoryMessageBus(MessageBus):
    """基于内存字典的默认 MessageBus 实现。"""

    def __init__(self):
        self._subscribers: dict[str, Callable[[dict], Awaitable[None]]] = {}

    async def send(self, sender: str, recipient: str, payload: dict) -> None:
        callback = self._subscribers.get(recipient)
        if callback is None:
            return
        try:
            await callback(payload)
        except Exception:
            # fire-and-forget：接收方异常不影响发送方
            pass

    async def broadcast(self, sender: str, payload: dict, *, exclude: str | None = None) -> None:
        tasks = []
        for name, callback in self._subscribers.items():
            if name == exclude:
                continue
            tasks.append(self._invoke_safe(callback, payload))
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    @staticmethod
    async def _invoke_safe(callback, payload: dict) -> None:
        try:
            await callback(payload)
        except Exception:
            # 单个订阅者异常不影响其他订阅者
            pass

    def subscribe(self, agent_name: str, callback: Callable[[dict], Awaitable[None]]) -> None:
        self._subscribers[agent_name] = callback

    def unsubscribe(self, agent_name: str) -> None:
        self._subscribers.pop(agent_name, None)
"""Redis-backed MessageBus 实现 —— 支持多进程/多机器 Agent 通信。

依赖 `redis` (>=5.0) 和运行中的 Redis 服务。
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
from typing import Awaitable, Callable

import redis.asyncio as aioredis

from multi_agent.message_bus import MessageBus

logger = logging.getLogger(__name__)


class RedisMessageBus(MessageBus):
    """基于 Redis Pub/Sub 的 Agent 间消息总线。

    每个 Agent 使用一个 Redis Channel（channel 名 = agent_name）。
    """

    def __init__(self, redis_url: str = "redis://localhost:6379", channel_prefix: str = "agentbus:"):
        self._redis_url = redis_url
        self._channel_prefix = channel_prefix
        self._client: aioredis.Redis | None = None
        self._pubsub: aioredis.client.PubSub | None = None
        self._subscribers: dict[str, Callable[[dict], Awaitable[None]]] = {}
        self._listen_tasks: dict[str, asyncio.Task] = {}
        self._known_agents: set[str] = set()

    @property
    def client(self) -> aioredis.Redis:
        if self._client is None:
            self._client = aioredis.from_url(self._redis_url, decode_responses=True)
        return self._client

    def _channel(self, agent_name: str) -> str:
        return f"{self._channel_prefix}{agent_name}"

    # ------------------------------------------------------------------
    # MessageBus 接口
    # ------------------------------------------------------------------

    async def send(self, sender: str, recipient: str, payload: dict) -> None:
        channel = self._channel(recipient)
        try:
            await self.client.publish(channel, json.dumps(payload, ensure_ascii=False, default=str))
        except Exception:
            logger.warning("RedisMessageBus.send(%s -> %s) failed", sender, recipient, exc_info=True)

    async def broadcast(self, sender: str, payload: dict, *, exclude: str | None = None) -> None:
        msg = json.dumps(payload, ensure_ascii=False, default=str)
        targets = [a for a in self._known_agents if a != exclude]
        if not targets:
            return
        try:
            async with self.client.pipeline(transaction=False) as pipe:
                for agent in targets:
                    published = pipe.publish(self._channel(agent), msg)
                    if inspect.isawaitable(published):
                        await published
                await pipe.execute()
        except Exception:
            logger.warning("RedisMessageBus.broadcast(%s) failed", sender, exc_info=True)

    def subscribe(self, agent_name: str, callback: Callable[[dict], Awaitable[None]]) -> None:
        if agent_name in self._listen_tasks:
            self.unsubscribe(agent_name)

        self._subscribers[agent_name] = callback
        self._known_agents.add(agent_name)
        task = asyncio.create_task(self._listen(agent_name, callback))
        self._listen_tasks[agent_name] = task

    def unsubscribe(self, agent_name: str) -> None:
        self._subscribers.pop(agent_name, None)
        self._known_agents.discard(agent_name)
        task = self._listen_tasks.pop(agent_name, None)
        if task is not None:
            task.cancel()

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    async def _listen(self, agent_name: str, callback: Callable[[dict], Awaitable[None]]) -> None:
        channel = self._channel(agent_name)
        pubsub = self.client.pubsub()
        await pubsub.subscribe(channel)
        try:
            async for message in pubsub.listen():
                if message["type"] != "message":
                    continue
                try:
                    payload = json.loads(message["data"])
                except (json.JSONDecodeError, TypeError):
                    logger.warning("RedisMessageBus: invalid JSON on channel %s", channel)
                    continue
                try:
                    await callback(payload)
                except Exception:
                    logger.warning(
                        "RedisMessageBus: callback error for agent %s", agent_name, exc_info=True
                    )
        except asyncio.CancelledError:
            pass
        finally:
            await pubsub.unsubscribe(channel)
            await pubsub.aclose()  # type: ignore[attr-defined]

    async def close(self) -> None:
        """关闭所有订阅和 Redis 连接。"""
        for agent_name in list(self._listen_tasks):
            self.unsubscribe(agent_name)
        if self._client is not None:
            await self._client.aclose()  # type: ignore[attr-defined]
            self._client = None

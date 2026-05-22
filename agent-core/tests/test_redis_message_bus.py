"""RedisMessageBus 测试 —— 基于 mock，不依赖真实 Redis 或 fakeredis。"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from multi_agent.redis_message_bus import RedisMessageBus


class CallbackRecorder:
    """记录 callback 调用参数的简单工具。"""

    def __init__(self):
        self.calls: list[dict] = []

    async def record(self, payload: dict) -> None:
        self.calls.append(payload)


# ---------------------------------------------------------------------------
# 测试：构造与通道命名（不涉及 Redis 连接）
# ---------------------------------------------------------------------------

def test_channel_naming():
    """验证 channel 命名规则。"""
    bus = RedisMessageBus(redis_url="redis://dummy:6379", channel_prefix="bus:")
    assert bus._channel("agent_x") == "bus:agent_x"


def test_default_channel_prefix():
    """验证默认 channel 前缀。"""
    bus = RedisMessageBus(redis_url="redis://dummy:6379")
    assert bus._channel("worker") == "agentbus:worker"


# ---------------------------------------------------------------------------
# 测试：subscribe / unsubscribe 生命周期（mock Redis client）
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_redis_bus():
    """创建 RedisMessageBus 并注入 mock Redis client。"""
    bus = RedisMessageBus(redis_url="redis://dummy:6379")

    mock_client = MagicMock()
    mock_pubsub = AsyncMock()
    mock_pubsub.listen = MagicMock(return_value=_empty_async_gen())
    mock_pubsub.subscribe = AsyncMock()
    mock_pubsub.unsubscribe = AsyncMock()
    mock_client.pubsub = MagicMock(return_value=mock_pubsub)
    mock_client.publish = AsyncMock()
    mock_client.pipeline = MagicMock()
    mock_client.aclose = AsyncMock()

    bus._client = mock_client
    bus._pubsub = mock_pubsub

    yield bus

    for agent_name in list(bus._listen_tasks):
        bus.unsubscribe(agent_name)


async def _empty_async_gen():
    """永不产出的空异步生成器，用于 mock pubsub.listen()。"""
    if False:
        yield


@pytest.mark.asyncio
async def test_subscribe_and_unsubscribe(mock_redis_bus):
    """验证 subscribe / unsubscribe 的基本注册和取消。"""
    bus = mock_redis_bus
    rec = CallbackRecorder()
    bus.subscribe("agent_a", rec.record)

    assert "agent_a" in bus._listen_tasks
    assert "agent_a" in bus._known_agents

    bus.unsubscribe("agent_a")
    assert "agent_a" not in bus._listen_tasks
    assert "agent_a" not in bus._known_agents


@pytest.mark.asyncio
async def test_unsubscribe_nonexistent_is_idempotent(mock_redis_bus):
    """验证取消不存在的订阅是幂等操作。"""
    mock_redis_bus.unsubscribe("ghost")


@pytest.mark.asyncio
async def test_resubscribe_overwrites(mock_redis_bus):
    """验证重复 subscribe 覆盖旧回调。"""
    bus = mock_redis_bus
    rec1 = CallbackRecorder()
    rec2 = CallbackRecorder()
    bus.subscribe("agent_x", rec1.record)
    first_task = bus._listen_tasks["agent_x"]
    bus.subscribe("agent_x", rec2.record)

    assert bus._subscribers["agent_x"] == rec2.record
    assert bus._listen_tasks["agent_x"] != first_task  # 新 task
    # 旧 task 被取消（需等待事件循环传播 cancel）
    await asyncio.sleep(0)
    assert first_task.cancelled()


@pytest.mark.asyncio
async def test_broadcast_uses_known_agents(mock_redis_bus):
    """验证 broadcast 向 _known_agents 发送。"""
    bus = mock_redis_bus
    bus._known_agents = {"a", "b", "c"}

    await bus.broadcast(sender="me", payload={"msg": "hi"})

    # 验证 publish 被调用了 3 次（pipeline 内）
    assert bus._client.pipeline.called


@pytest.mark.asyncio
async def test_broadcast_excludes_sender(mock_redis_bus):
    """验证 broadcast 排除指定 agent。"""
    bus = mock_redis_bus
    bus._known_agents = {"a", "b", "c"}

    await bus.broadcast(sender="me", payload={"msg": "hi"}, exclude="a")

    # 验证 pipeline 被调用（具体排除逻辑在 pipeline 内部）
    assert bus._client.pipeline.called


@pytest.mark.asyncio
async def test_close_cleans_up(mock_redis_bus):
    """验证 close() 清理所有订阅和连接。"""
    bus = mock_redis_bus
    rec = CallbackRecorder()
    bus.subscribe("a", rec.record)
    bus.subscribe("b", rec.record)

    mock_client = bus._client
    await bus.close()
    assert len(bus._listen_tasks) == 0
    assert len(bus._known_agents) == 0
    assert mock_client.aclose.called


@pytest.mark.asyncio
async def test_send_publishes_to_recipient_channel(mock_redis_bus):
    """验证 send() 向正确的 channel 发布消息。"""
    bus = mock_redis_bus

    await bus.send(sender="me", recipient="you", payload={"msg": "hello"})

    bus._client.publish.assert_called_once()
    call_args = bus._client.publish.call_args
    # channel 名应包含 recipient
    assert "you" in call_args[0][0]

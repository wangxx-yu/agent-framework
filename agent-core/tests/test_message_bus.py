"""Tests for multi_agent/message_bus.py - MessageBus 抽象与 InMemoryMessageBus。"""
from __future__ import annotations

import asyncio

import pytest

from multi_agent.message_bus import InMemoryMessageBus


# ---------------------------------------------------------------------------
# 订阅 / 取消订阅
# ---------------------------------------------------------------------------
def test_subscribe_and_unsubscribe() -> None:
    bus = InMemoryMessageBus()
    assert len(bus._subscribers) == 0
    bus.subscribe("agent-a", _noop())
    assert "agent-a" in bus._subscribers
    bus.unsubscribe("agent-a")
    assert "agent-a" not in bus._subscribers


def test_unsubscribe_nonexistent_is_idempotent() -> None:
    bus = InMemoryMessageBus()
    bus.unsubscribe("phantom")  # 不抛异常


def test_resubscribe_overwrites() -> None:
    bus = InMemoryMessageBus()
    calls_a: list[str] = []
    calls_b: list[str] = []

    async def cb_a(p: dict) -> None:
        calls_a.append(p["msg"])

    async def cb_b(p: dict) -> None:
        calls_b.append(p["msg"])

    bus.subscribe("x", cb_a)
    bus.subscribe("x", cb_b)  # 覆盖
    assert len(bus._subscribers) == 1


# ---------------------------------------------------------------------------
# send（P2P）
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_send_delivers_to_correct_agent() -> None:
    bus = InMemoryMessageBus()
    received: list[dict] = []

    async def handler(p: dict) -> None:
        received.append(p)

    bus.subscribe("bob", handler)
    await bus.send("alice", "bob", {"msg": "hello"})
    assert len(received) == 1
    assert received[0] == {"msg": "hello"}


@pytest.mark.asyncio
async def test_send_to_unsubscribed_agent_is_noop() -> None:
    bus = InMemoryMessageBus()
    # 不应抛异常
    await bus.send("alice", "nobody", {"msg": "hello"})


@pytest.mark.asyncio
async def test_send_does_not_deliver_to_other_agents() -> None:
    bus = InMemoryMessageBus()
    received_c: list[dict] = []

    async def handler_c(p: dict) -> None:
        received_c.append(p)

    async def handler_d(p: dict) -> None:
        pytest.fail("agent-d should not receive P2P message for agent-c")

    bus.subscribe("c", handler_c)
    bus.subscribe("d", handler_d)
    await bus.send("a", "c", {"msg": "only-c"})
    assert len(received_c) == 1


@pytest.mark.asyncio
async def test_send_is_fire_and_forget_on_callback_exception() -> None:
    """接收方抛异常不影响发送方（fire-and-forget 语义）。"""
    bus = InMemoryMessageBus()

    async def evil(_p: dict) -> None:
        raise RuntimeError("boom")

    bus.subscribe("evil", evil)
    # 不应传播异常
    await bus.send("a", "evil", {"msg": "hello"})


# ---------------------------------------------------------------------------
# broadcast
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_broadcast_delivers_to_all_subscribers() -> None:
    bus = InMemoryMessageBus()
    all_received: dict[str, list[dict]] = {"a": [], "b": [], "c": []}

    for name in ("a", "b", "c"):

        async def make_handler(n: str = name) -> None:
            async def h(p: dict) -> None:
                all_received[n].append(p)

            return h

        bus.subscribe(name, await make_handler())

    await bus.broadcast("sender", {"msg": "all"})
    assert len(all_received["a"]) == 1
    assert len(all_received["b"]) == 1
    assert len(all_received["c"]) == 1
    assert all_received["a"][0] == {"msg": "all"}


@pytest.mark.asyncio
async def test_broadcast_excludes_specified_agent() -> None:
    bus = InMemoryMessageBus()
    received_x: list[dict] = []
    received_y: list[dict] = []

    async def hx(p: dict) -> None:
        received_x.append(p)

    async def hy(p: dict) -> None:
        received_y.append(p)

    bus.subscribe("x", hx)
    bus.subscribe("y", hy)
    await bus.broadcast("sender", {"msg": "hi"}, exclude="x")
    assert len(received_x) == 0
    assert len(received_y) == 1


@pytest.mark.asyncio
async def test_broadcast_with_no_subscribers_is_noop() -> None:
    bus = InMemoryMessageBus()
    await bus.broadcast("sender", {"msg": "hi"})


@pytest.mark.asyncio
async def test_broadcast_single_callback_exception_does_not_block_others() -> None:
    bus = InMemoryMessageBus()
    good_received: list[dict] = []

    async def evil(p: dict) -> None:
        raise RuntimeError("boom")

    async def good(p: dict) -> None:
        good_received.append(p)

    bus.subscribe("evil", evil)
    bus.subscribe("good", good)
    await bus.broadcast("sender", {"msg": "hi"})
    assert len(good_received) == 1


# ---------------------------------------------------------------------------
# 并发
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_concurrent_sends_do_not_corrupt() -> None:
    bus = InMemoryMessageBus()
    received: list[dict] = []

    async def handler(p: dict) -> None:
        received.append(p)

    bus.subscribe("r", handler)
    await asyncio.gather(
        *(bus.send("sender", "r", {"n": i}) for i in range(100))
    )
    assert len(received) == 100
    nums = {p["n"] for p in received}
    assert nums == set(range(100))


@pytest.mark.asyncio
async def test_concurrent_broadcast_covers_all() -> None:
    bus = InMemoryMessageBus()
    received_a: list[dict] = []
    received_b: list[dict] = []

    async def ha(p: dict) -> None:
        received_a.append(p)

    async def hb(p: dict) -> None:
        received_b.append(p)

    bus.subscribe("a", ha)
    bus.subscribe("b", hb)
    await asyncio.gather(
        *(bus.broadcast("s", {"n": i}) for i in range(50))
    )
    assert len(received_a) == 50
    assert len(received_b) == 50


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _noop():
    async def noop(_p: dict) -> None:
        pass

    return noop
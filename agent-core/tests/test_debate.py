"""Tests for multi_agent/adversarial_debate.py —— 对抗辩论编排器。"""

from __future__ import annotations


import pytest

from multi_agent.adversarial_debate import AdversarialDebateOrchestrator
from multi_agent.message_bus import InMemoryMessageBus
from multi_agent.types import DebateResult, DebateRound


# ---------------------------------------------------------------------------
# Mock LLM client
# ---------------------------------------------------------------------------

class MockLLMClient:
    """返回预置回复的轻量 LLM mock，不发起真实 API 调用。"""

    def __init__(self, responses: list[str] | None = None):
        self.responses = responses or []
        self.calls: list[dict] = []       # 记录每次调用的参数
        self._idx = 0

    async def chat(self, messages, system_prompt="", **kwargs):
        self.calls.append({
            "messages": messages,
            "system_prompt": system_prompt,
        })
        if self._idx < len(self.responses):
            content = self.responses[self._idx]
        else:
            content = "默认回复"
        self._idx += 1
        return {"choices": [{"message": {"content": content}}]}


# ---------------------------------------------------------------------------
# 辅助
# ---------------------------------------------------------------------------

def make_bus() -> InMemoryMessageBus:
    return InMemoryMessageBus()


# ---------------------------------------------------------------------------
# DebateResult 结构
# ---------------------------------------------------------------------------

def test_debate_result_defaults() -> None:
    r = DebateResult(topic="测试")
    assert r.topic == "测试"
    assert r.rounds == []
    assert r.verdict == ""
    assert r.synthesis == ""
    assert r.pro_votes == []
    assert r.con_votes == []


def test_debate_round_fields() -> None:
    dr = DebateRound(round_num=1, pro_argument="P", con_argument="C")
    assert dr.round_num == 1
    assert dr.pro_argument == "P"
    assert dr.con_argument == "C"


# ---------------------------------------------------------------------------
# 构造参数校验
# ---------------------------------------------------------------------------

def test_rounds_must_be_at_least_1() -> None:
    with pytest.raises(ValueError, match="rounds"):
        AdversarialDebateOrchestrator(llm=MockLLMClient(), bus=make_bus(), rounds=0)


def test_default_rounds_is_3() -> None:
    orch = AdversarialDebateOrchestrator(llm=MockLLMClient(), bus=make_bus())
    assert orch.rounds == 3


# ---------------------------------------------------------------------------
# 单轮辩论（1 round）
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_single_round_debate() -> None:
    """1 轮辩论：一次 Pro + 一次 Con + 终裁 + 摘要 + 论点提取。"""
    responses = [
        "正方开场论点",   # ProAgent round 1
        "反方开场反驳",   # ConAgent round 1
        "裁决结论",       # Judge verdict
        "综合摘要内容",   # Judge synthesis
        "1. 正方要点一\n2. 正方要点二\n3. 正方要点三",   # ProAgent key points
        "1. 反方要点一\n2. 反方要点二\n3. 反方要点三",   # ConAgent key points
    ]
    llm = MockLLMClient(responses=responses)
    bus = make_bus()
    orch = AdversarialDebateOrchestrator(llm=llm, bus=bus, rounds=1)

    result = await orch.debate("AI 是否威胁人类")

    assert result.topic == "AI 是否威胁人类"
    assert len(result.rounds) == 1
    assert result.rounds[0].pro_argument == "正方开场论点"
    assert result.rounds[0].con_argument == "反方开场反驳"
    assert result.verdict == "裁决结论"
    assert result.synthesis == "综合摘要内容"
    assert "正方要点一" in result.pro_votes
    assert "反方要点一" in result.con_votes
    # 验证 LLM 被调用了正确次数：2(round1) + 1(verdict) + 1(synthesis) + 2(points) = 6
    assert llm._idx == 6


# ---------------------------------------------------------------------------
# 多轮辩论（3 rounds）
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_multi_round_debate() -> None:
    """3 轮辩论：验证每轮记录正确。"""
    responses = [
        # Round 1
        "R1-正方", "R1-反方",
        # Round 2
        "R2-正方", "R2-反方",
        # Round 3
        "R3-正方", "R3-反方",
        # Judge
        "最终裁决",
        "综合摘要",
        "1. P1\n2. P2\n3. P3",
        "1. C1\n2. C2\n3. C3",
    ]
    llm = MockLLMClient(responses=responses)
    orch = AdversarialDebateOrchestrator(llm=llm, bus=make_bus(), rounds=3)

    result = await orch.debate("远程办公的利弊")

    assert len(result.rounds) == 3
    assert result.rounds[0].pro_argument == "R1-正方"
    assert result.rounds[0].con_argument == "R1-反方"
    assert result.rounds[1].pro_argument == "R2-正方"
    assert result.rounds[1].con_argument == "R2-反方"
    assert result.rounds[2].pro_argument == "R3-正方"
    assert result.rounds[2].con_argument == "R3-反方"
    assert result.verdict == "最终裁决"


# ---------------------------------------------------------------------------
# MessageBus 通信
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_message_bus_used_for_communication() -> None:
    """验证每次 Agent 发言后都会通过 MessageBus 发送给对手。"""
    received: list[dict] = []

    async def capture(payload: dict) -> None:
        received.append(payload)

    bus = make_bus()
    bus.subscribe("ProAgent", capture)
    bus.subscribe("ConAgent", capture)

    responses = [
        "正方", "反方",
        "裁决", "摘要",
        "1. a\n2. b\n3. c",
        "1. d\n2. e\n3. f",
    ]
    orch = AdversarialDebateOrchestrator(llm=MockLLMClient(responses=responses), bus=bus, rounds=1)

    await orch.debate("测试议题")

    # round 1: ProAgent 发言 → send to ConAgent, ConAgent 发言 → send to ProAgent
    # 共计 2 条 send
    assert len(received) >= 2
    assert any("正方" in str(p.get("content", "")) for p in received)
    assert any("反方" in str(p.get("content", "")) for p in received)


# ---------------------------------------------------------------------------
# 转录生成
# ---------------------------------------------------------------------------

def test_build_transcript() -> None:
    rounds = [
        DebateRound(round_num=1, pro_argument="P1", con_argument="C1"),
        DebateRound(round_num=2, pro_argument="P2", con_argument="C2"),
    ]
    transcript = AdversarialDebateOrchestrator._build_transcript("测试议题", rounds)
    assert "测试议题" in transcript
    assert "第 1 轮" in transcript
    assert "第 2 轮" in transcript
    assert "P1" in transcript
    assert "C1" in transcript
    assert "P2" in transcript
    assert "C2" in transcript


# ---------------------------------------------------------------------------
# 要点解析
# ---------------------------------------------------------------------------

def test_parse_points() -> None:
    raw = "1. 人工智能可以替代重复性劳动\n2. 远程办公显著提升工作效率\n3. 开源软件比闭源更安全可靠"
    points = AdversarialDebateOrchestrator._parse_points(raw)
    assert len(points) == 3
    assert "人工智能" in points[0]
    assert "远程办公" in points[1]
    assert "开源" in points[2]


def test_parse_points_filters_short() -> None:
    raw = "1. A\n2. 这是一个完整的论点"
    points = AdversarialDebateOrchestrator._parse_points(raw)
    # "1. A" stripped to "A" which is < 5 chars, filtered out
    assert len(points) == 1
    assert "这是一个完整的论点" in points


def test_parse_points_empty_input() -> None:
    assert AdversarialDebateOrchestrator._parse_points("") == []
    assert AdversarialDebateOrchestrator._parse_points("\n\n") == []
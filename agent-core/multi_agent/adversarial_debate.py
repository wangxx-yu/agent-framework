"""多智能体对抗辩论编排器 —— 正反双方交替辩论并由裁判终裁"""

## 文件职责：对抗辩论编排器：ProAgent/ConAgent/JudgeAgent 三轮辩论与终裁
from __future__ import annotations

from typing import TYPE_CHECKING

from core.llm import LLMClient
from multi_agent.message_bus import MessageBus
from multi_agent.types import DebateResult, DebateRound

if TYPE_CHECKING:
    pass

PRO_SYSTEM = """你是一位正方辩手（ProAgent）。你的任务是为给定议题提供正面、支持性的论证。
仔细阅读反方的反驳后进行有力回应，但始终保持专业、理性，用事实和逻辑说话。"""

CON_SYSTEM = """你是一位反方辩手（ConAgent）。你的任务是为给定议题提供反面、批判性的论证。
仔细阅读正方的论述后进行有力反驳，但始终保持专业、理性，用事实和逻辑说话。"""

JUDGE_SYSTEM = """你是一位公正的裁判（JudgeAgent）。请根据双方全部辩论内容做出最终裁决。
输出应包含三个方面：
1. 对双方核心论点的客观评价
2. 最终裁决倾向（支持正方 / 支持反方 / 双方持平）
3. 200 字以内的综合摘要"""


class AdversarialDebateOrchestrator:
    """多 Agent 对抗辩论编排器。

    一次完整辩论 = N 轮正反方交替 + 1 次裁判终裁。
    Agent 间通过 MessageBus 发送各自论据，另一方自动接收，
    无需显式传递上下文。
    """

    def __init__(
        self,
        llm: LLMClient,
        bus: MessageBus,
        rounds: int = 3,
    ):
        if rounds < 1:
            raise ValueError("rounds must be >= 1")
        self.llm = llm
        self.bus = bus
        self.rounds = rounds
        self._pro_name = "ProAgent"
        self._con_name = "ConAgent"
        self._judge_name = "JudgeAgent"

    # ------------------------------------------------------------------
    # 公开入口
    # ------------------------------------------------------------------

    async def debate(self, topic: str) -> DebateResult:
        """执行完整辩论流程，返回 DebateResult。

        流程：
        1. 第1轮：ProAgent 开场 → ConAgent 回应
        2. 第2..N轮：双方交替回应对手上一轮观点
        3. Judge 终裁 + 综合摘要
        """
        result = DebateResult(topic=topic)

        # ---- 第 1 轮：开场 ----
        pro_msg = await self._call_agent(
            self._pro_name, PRO_SYSTEM,
            f"议题：{topic}\n\n请发表你的开场陈述，阐述支持立场的主要论点。",
        )
        await self._publish(self._pro_name, self._con_name, pro_msg)

        con_msg = await self._call_agent(
            self._con_name, CON_SYSTEM,
            f"议题：{topic}\n\n正方开场陈述：\n{pro_msg}\n\n请发表你的开场陈述并逐条反驳正方论点。",
        )
        await self._publish(self._con_name, self._pro_name, con_msg)

        result.rounds.append(DebateRound(
            round_num=1,
            pro_argument=pro_msg,
            con_argument=con_msg,
        ))

        # ---- 第 2..N 轮：交替辩论 ----
        for r in range(2, self.rounds + 1):
            pro_msg = await self._call_agent(
                self._pro_name, PRO_SYSTEM,
                f"议题：{topic}\n\n上一轮反方回应：\n{con_msg}\n\n请回应反方的反驳，强化你的立场。",
            )
            await self._publish(self._pro_name, self._con_name, pro_msg)

            con_msg = await self._call_agent(
                self._con_name, CON_SYSTEM,
                f"议题：{topic}\n\n正方最新回应：\n{pro_msg}\n\n请回应正方，强化你的反驳立场。",
            )
            await self._publish(self._con_name, self._pro_name, con_msg)

            result.rounds.append(DebateRound(
                round_num=r,
                pro_argument=pro_msg,
                con_argument=con_msg,
            ))

        # ---- 终裁 ----
        transcript = self._build_transcript(topic, result.rounds)
        verdict = await self._call_agent(
            self._judge_name, JUDGE_SYSTEM,
            f"议题：{topic}\n\n完整辩论记录：\n{transcript}\n\n请做出最终裁决。",
        )
        result.verdict = verdict

        # 综合摘要
        result.synthesis = await self._call_agent(
            self._judge_name, JUDGE_SYSTEM,
            f"议题：{topic}\n\n裁决：{verdict}\n\n请用 200 字以内给出综合摘要。",
        )

        # 关键论点提取
        pro_points = await self._call_agent(
            self._pro_name, PRO_SYSTEM,
            f"议题：{topic}\n\n请用 3 条简练的要点总结你方最核心的论点。每条不超过 50 字。",
        )
        con_points = await self._call_agent(
            self._con_name, CON_SYSTEM,
            f"议题：{topic}\n\n请用 3 条简练的要点总结你方最核心的论点。每条不超过 50 字。",
        )
        result.pro_votes = self._parse_points(pro_points)
        result.con_votes = self._parse_points(con_points)

        return result

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    async def _call_agent(self, name: str, system: str, prompt: str) -> str:
        """调用 LLM 以该 Agent 身份生成回复。"""
        resp = await self.llm.chat(
            messages=[{"role": "user", "content": prompt}],
            system_prompt=system,
        )
        return resp["choices"][0]["message"].get("content", "")

    async def _publish(self, sender: str, recipient: str, content: str) -> None:
        """通过 MessageBus 向对手发送最新观点。fire-and-forget。"""
        try:
            await self.bus.send(sender, recipient, {"content": content, "from": sender})
        except Exception:
            pass  # 通信失败不阻塞辩论流程

    @staticmethod
    def _build_transcript(topic: str, rounds: list[DebateRound]) -> str:
        lines = [f"辩论议题：{topic}\n"]
        for r in rounds:
            lines.append(f"=== 第 {r.round_num} 轮 ===")
            lines.append(f"【正方】{r.pro_argument}")
            lines.append(f"【反方】{r.con_argument}")
            lines.append("")
        return "\n".join(lines)

    @staticmethod
    def _parse_points(raw: str) -> list[str]:
        """将 LLM 返回的要点文本拆分为列表。"""
        points = [line.strip(" -–·0123456789.、)）") for line in raw.split("\n") if line.strip()]
        return [p for p in points if len(p) >= 5][:5]
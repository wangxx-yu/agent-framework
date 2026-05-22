"""上下文压缩器 —— token 预算不足时自动压缩历史消息"""

## 文件职责：上下文压缩器：超长对话历史的摘要与裁剪
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from core.llm import LLMClient
from token_budget import TokenBudget

if TYPE_CHECKING:
    from memory.long_term_memory import LongTermMemory
    from observability.metrics import MetricsCollector


@dataclass
class CompactConfig:
    trigger_pct: float = 0.85
    keep_recent: int = 10
    summary_prompt: str = "将以下对话历史压缩为一句话摘要，保留所有关键决策。"


class ContextCompressor:
    def __init__(
        self,
        llm: LLMClient,
        config: CompactConfig | None = None,
        *,
        long_term_memory: LongTermMemory | None = None,
        metrics_collector: MetricsCollector | None = None,
    ):
        self.llm = llm
        self.config = config or CompactConfig()
        self._ltm = long_term_memory
        self._metrics = metrics_collector

    def should_compact(self, budget: TokenBudget) -> bool:
        return budget.budget > 0 and budget.used >= budget.budget * self.config.trigger_pct

    async def compact(self, messages: list[dict], budget: TokenBudget) -> list[dict]:
        if len(messages) <= self.config.keep_recent:
            return messages
        old = messages[: -self.config.keep_recent]
        recent = messages[-self.config.keep_recent :]
        if self._ltm is not None:
            self._save_to_ltm(old)
        summary = await self._summarize(old)
        compressed = [{"role": "system", "content": f"[上下文摘要] {summary}"}, *recent]
        budget.used = TokenBudget.estimate_tokens(str(compressed))
        if self._metrics is not None:
            await self._metrics.record_compaction(len(old), len(recent))
        return compressed

    def _save_to_ltm(self, messages: list[dict]) -> None:
        """压缩前将 assistant 的关键决策存入 LongTermMemory。"""
        ts = int(time.time())
        for i, m in enumerate(messages):
            if m.get("role") != "assistant":
                continue
            content = m.get("content", "")
            if len(content) <= 50:
                continue
            self._ltm.remember(  # type: ignore[union-attr]
                key=f"compact_{ts}_{i}",
                content=content,
                category="compressed",
            )

    async def _summarize(self, messages: list[dict]) -> str:
        text = "\n".join(
            f"{m['role']}: {m.get('content', '')[:500]}" for m in messages if m.get("content")
        )
        response = await self.llm.chat(
            messages=[{"role": "user", "content": text}],
            system_prompt=self.config.summary_prompt,
        )
        return response["choices"][0]["message"].get("content", "")

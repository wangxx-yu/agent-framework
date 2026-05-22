"""Token 预算管理 —— 跟踪 token 消耗并触发压缩"""

## 文件职责：Token 预算管理：上下文窗口剩余容量计算与裁剪触发
from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class TokenBudget:
    budget: int
    used: int = 0
    continuation_count: int = 0

    COMPLETION_THRESHOLD = 0.9
    DIMINISHING_THRESHOLD = 500

    # ── Per-tenant budget registry ──────────────────────
    _tenant_budgets: dict[str, TokenBudget] = field(default_factory=dict, init=False)

    @classmethod
    def get_tenant(cls, tenant_id: str, budget: int = 200_000) -> TokenBudget:
        """获取或创建租户级 Token 预算。"""
        if tenant_id not in cls._tenant_budgets:
            cls._tenant_budgets[tenant_id] = cls(budget=budget)
        return cls._tenant_budgets[tenant_id]

    @classmethod
    def reset_tenant(cls, tenant_id: str):
        """重置租户级预算（计费周期结束后调用）。"""
        cls._tenant_budgets.pop(tenant_id, None)

    @property
    def pct(self) -> int:
        return round((self.used / self.budget) * 100) if self.budget > 0 else 0

    @property
    def remaining(self) -> int:
        return max(0, self.budget - self.used)

    @property
    def is_exhausted(self) -> bool:
        return self.used >= self.budget

    def consume(self, tokens: int) -> bool:
        self.used += tokens
        return self.is_exhausted

    def should_compact(self) -> bool:
        return self.used >= self.budget * self.COMPLETION_THRESHOLD

    @staticmethod
    def estimate_tokens(text: str) -> int:
        return len(text) // 3

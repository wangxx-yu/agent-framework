"""降级策略 —— 重试失败后执行备选方案"""

## 文件职责：兜底策略：工具执行失败后的重试、跳过、人工介入决策
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

from recovery.error_classifier import ErrorCategory, ErrorClassifier
from recovery.retry import RetryConfig, RetryPolicy


class FallbackAction(str, Enum):
    RETRY = "retry"
    SKIP = "skip"
    ABORT = "abort"
    ASK_HUMAN = "ask_human"
    USE_DEFAULT = "use_default"


@dataclass
class FallbackResult:
    success: bool
    tool_name: str = ""
    data: Any = None
    error: str | None = None
    action_taken: FallbackAction = FallbackAction.ABORT
    attempts: list[dict] = field(default_factory=list)
    interrupt: dict[str, Any] | None = None


class FallbackStrategy:
    """单步降级策略: 重试 → 跳过 → 用默认值 → 问人 → 放弃"""

    def __init__(
        self,
        max_retries: int = 2,
        default_value: Any = None,
        allow_skip: bool = False,
        ask_human: bool = False,
    ):
        self.max_retries = max_retries
        self.default_value = default_value
        self.allow_skip = allow_skip
        self.ask_human = ask_human
        self._retry_policy = RetryPolicy(RetryConfig(max_retries=max_retries))

    async def execute(
        self, action: Callable, tool_name: str = "",
        human_callback: Callable | None = None,
    ) -> FallbackResult:
        # 1. 重试
        success, result, attempts = await self._retry_policy.execute(action, tool_name)
        if success:
            return FallbackResult(
                tool_name=tool_name,
                success=True,
                data=result,
                action_taken=FallbackAction.RETRY,
                attempts=attempts,
            )

        last_error = attempts[-1]["error"] if attempts else "未知错误"
        category = ErrorClassifier.classify(last_error)

        # 2. 可跳过
        if self.allow_skip and category == ErrorCategory.DEGRADABLE:
            return FallbackResult(
                tool_name=tool_name,
                success=True,
                data=self.default_value,
                action_taken=FallbackAction.SKIP,
                error=last_error,
                attempts=attempts,
            )

        # 3. 用默认值
        if self.default_value is not None:
            return FallbackResult(
                tool_name=tool_name,
                success=True,
                data=self.default_value,
                action_taken=FallbackAction.USE_DEFAULT,
                error=last_error,
                attempts=attempts,
            )

        # 4. 问人
        if self.ask_human and human_callback:
            human_decision = await human_callback(tool_name, last_error)
            if human_decision:
                return FallbackResult(
                    tool_name=tool_name,
                    success=False,
                    action_taken=FallbackAction.ASK_HUMAN,
                    error=last_error,
                    attempts=attempts,
                    interrupt=human_decision,
                )

        # 5. 放弃
        return FallbackResult(
            tool_name=tool_name,
            success=False,
            error=last_error,
            action_taken=FallbackAction.ABORT,
            attempts=attempts,
        )


class FallbackChain:
    """多步降级链: 串联多个备选方案"""

    def __init__(self):
        self._actions: list[Callable] = []
        self._labels: list[str] = []

    def add(self, action: Callable, label: str = "") -> "FallbackChain":
        self._actions.append(action)
        self._labels.append(label or f"action_{len(self._actions)}")
        return self

    async def execute(self) -> FallbackResult:
        """按顺序尝试，第一个成功即返回"""
        for i, (action, label) in enumerate(zip(self._actions, self._labels)):
            try:
                result = await action()
                return FallbackResult(
                    success=True, data=result,
                    action_taken=FallbackAction(label) if label in FallbackAction.__members__ else FallbackAction.RETRY,
                )
            except Exception as e:
                if i == len(self._actions) - 1:
                    return FallbackResult(success=False, error=str(e))
        return FallbackResult(success=False, error="无可用备选方案")

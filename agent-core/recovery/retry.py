"""重试策略 —— 指数退避 + jitter + 最大重试"""

## 文件职责：重试策略：指数退避、抖动、最大重试次数控制
from __future__ import annotations

import asyncio
import functools
import random
from dataclasses import dataclass
from typing import Any, Callable

from recovery.error_classifier import ErrorClassifier


@dataclass
class RetryConfig:
    max_retries: int = 3
    base_delay: float = 1.0
    max_delay: float = 60.0
    backoff_factor: float = 2.0
    jitter: bool = True
    retryable_exceptions: tuple = (Exception,)

    def delay_for(self, attempt: int) -> float:
        delay = min(self.base_delay * (self.backoff_factor ** attempt), self.max_delay)
        if self.jitter:
            delay = delay * (0.5 + random.random())
        return delay


class RetryPolicy:
    """可重试操作包装器"""

    def __init__(self, config: RetryConfig | None = None):
        self.config = config or RetryConfig()

    async def execute(
        self, action: Callable, tool_name: str = "",
        on_retry: Callable | None = None,
    ) -> tuple[bool, Any, list[dict]]:
        """执行 action，失败时按策略重试。返回 (成功, 结果, 尝试历史)"""
        attempts: list[dict] = []
        for attempt in range(self.config.max_retries + 1):
            try:
                result = await action()
                attempts.append({"attempt": attempt, "status": "success"})
                return True, result, attempts
            except Exception as e:
                category = ErrorClassifier.classify(e)
                attempts.append({
                    "attempt": attempt, "status": "failed",
                    "error": str(e)[:200], "category": category.value,
                })

                if not ErrorClassifier.is_retryable(e):
                    break

                if attempt < self.config.max_retries:
                    delay = self.config.delay_for(attempt)
                    if on_retry:
                        on_retry(attempt + 1, self.config.max_retries, delay, str(e))
                    await asyncio.sleep(delay)

        return False, None, attempts


def retry(max_retries: int = 3, base_delay: float = 1.0):
    """装饰器：给异步函数加重试"""
    policy = RetryPolicy(RetryConfig(max_retries=max_retries, base_delay=base_delay))

    def decorator(func):
        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            async def _action():
                return await func(*args, **kwargs)
            success, result, history = await policy.execute(_action, tool_name=func.__name__)
            if not success:
                raise RuntimeError(
                    f"{func.__name__} 重试 {max_retries} 次后仍然失败: {history}"
                )
            return result
        return wrapper
    return decorator

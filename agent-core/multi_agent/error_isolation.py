"""多Agent错误隔离 —— 一个Agent崩溃不影响其他Agent"""

## 文件职责：错误隔离执行器：异步并发执行多 Agent 任务，异常截获与分类
from __future__ import annotations

import asyncio
import traceback
from dataclasses import dataclass
from typing import Any

from recovery.error_classifier import ErrorCategory, ErrorClassifier
from recovery.retry import RetryConfig, RetryPolicy


@dataclass
class AgentExecutionResult:
    agent_name: str
    success: bool
    output: Any = None
    error: str | None = None
    error_category: ErrorCategory = ErrorCategory.FATAL
    turns: int = 0
    tokens: int = 0


class ErrorIsolationExecutor:
    """在隔离环境中执行Agent，错误不传播到其他Agent"""

    def __init__(self, max_retries: int = 2):
        self._retry_policy = RetryPolicy(RetryConfig(max_retries=max_retries, base_delay=0.5))
        self._results: dict[str, AgentExecutionResult] = {}

    async def execute(
        self, agent_name: str, action, timeout: float = 120.0
    ) -> AgentExecutionResult:
        """执行Agent任务，自动隔离错误"""
        try:
            async def _run():
                return await asyncio.wait_for(action(), timeout=timeout)

            success, result, history = await self._retry_policy.execute(_run, agent_name)
            if success:
                exec_result = AgentExecutionResult(
                    agent_name=agent_name,
                    success=True,
                    output=result,
                    turns=len(history),
                )
            else:
                last_attempt = history[-1] if history else {}
                error_msg = last_attempt.get("error", "") or f"Agent {agent_name} 执行失败"
                error_cat_str = last_attempt.get("category", "fatal")
                try:
                    error_cat = ErrorCategory(error_cat_str)
                except ValueError:
                    error_cat = ErrorCategory.FATAL
                exec_result = AgentExecutionResult(
                    agent_name=agent_name,
                    success=False,
                    error=error_msg,
                    error_category=error_cat,
                    turns=len(history),
                )
        except asyncio.TimeoutError:
            exec_result = AgentExecutionResult(
                agent_name=agent_name,
                success=False,
                error=f"Agent {agent_name} 执行超时 ({timeout}s)",
                error_category=ErrorCategory.TIMEOUT,
            )
        except Exception as e:
            exec_result = AgentExecutionResult(
                agent_name=agent_name,
                success=False,
                error=str(e),
                error_category=ErrorClassifier.classify(e),
            )

        self._results[agent_name] = exec_result
        return exec_result

    async def execute_all(
        self, tasks: dict[str, Any], timeout: float = 120.0
    ) -> list[AgentExecutionResult]:
        """并行执行多个Agent，互不干扰"""
        async def _run_one(name: str, action):
            return await self.execute(name, action, timeout)

        coroutines = [
            _run_one(name, action) for name, action in tasks.items()
        ]
        results = await asyncio.gather(*coroutines, return_exceptions=True)

        final_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                agent_name = list(tasks.keys())[i]
                final_results.append(AgentExecutionResult(
                    agent_name=agent_name,
                    success=False,
                    error=f"Agent 崩溃: {str(result)}\n{traceback.format_exc()}",
                    error_category=ErrorCategory.FATAL,
                ))
            else:
                final_results.append(result)
        return final_results

    def get_result(self, agent_name: str) -> AgentExecutionResult | None:
        return self._results.get(agent_name)

    @property
    def all_succeeded(self) -> bool:
        return all(r.success for r in self._results.values())

    @property
    def failure_summary(self) -> str:
        failures = [r for r in self._results.values() if not r.success]
        if not failures:
            return ""
        return "\n".join(f"- {f.agent_name}: {f.error}" for f in failures)

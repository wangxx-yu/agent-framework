"""指标收集 —— 内存中累计指标，提供 get_metrics() 接口"""

## 文件职责：指标收集器：token 用量、延迟、成功率的全局单例收集
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class TaskMetrics:
    task_id: str
    success: bool
    turns: int
    tokens: int
    elapsed_ms: float
    request_id: str = ""
    timestamp: float = field(default_factory=time.time)


class MetricsCollector:
    """内存中累计指标收集器"""

    def __init__(self):
        self._tasks: list[TaskMetrics] = []
        self._total_turns: int = 0
        self._total_tokens: int = 0
        self._success_count: int = 0
        self._failure_count: int = 0
        self._circuit_breaker_trips: int = 0
        self._start_time: float = time.time()
        # 性能压测用扩展指标
        self._llm_calls: list[dict] = []
        self._tool_execs: list[dict] = []
        self._retries: list[dict] = []
        self._degradations: list[dict] = []
        self._ltm_recalls: list[dict] = []
        self._compactions: list[dict] = []
        self._lock: asyncio.Lock | None = None  # 懒加载，避免模块导入时无 event loop

    def _get_lock(self) -> asyncio.Lock:
        """首次调用时在 running event loop 中创建 Lock。"""
        if self._lock is None:
            self._lock = asyncio.Lock()
        return self._lock

    async def record_task(self, task_id: str, success: bool, turns: int, tokens: int, elapsed_ms: float, request_id: str = "", tenant_id: str = ""):
        async with self._get_lock():
            task = TaskMetrics(
                task_id=task_id, success=success, turns=turns,
                tokens=tokens, elapsed_ms=elapsed_ms, request_id=request_id,
            )
            self._tasks.append(task)
            self._total_turns += turns
            self._total_tokens += tokens
            if success:
                self._success_count += 1
            else:
                self._failure_count += 1
            if len(self._tasks) > 1000:
                self._tasks = self._tasks[-1000:]

    async def record_circuit_breaker_trip(self):
        async with self._get_lock():
            self._circuit_breaker_trips += 1

    async def record_llm_call(self, latency_ms: float, tokens: int):
        async with self._get_lock():
            self._llm_calls.append({"latency_ms": latency_ms, "tokens": tokens, "ts": time.time()})

    async def record_tool_execution(self, tool_name: str, latency_ms: float, success: bool):
        async with self._get_lock():
            self._tool_execs.append({"tool": tool_name, "latency_ms": latency_ms, "success": success, "ts": time.time()})

    async def record_retry(self, attempts: int, error_category: str):
        async with self._get_lock():
            self._retries.append({"attempts": attempts, "error_category": error_category, "ts": time.time()})

    async def record_degradation(self, action: str):
        async with self._get_lock():
            self._degradations.append({"action": action, "ts": time.time()})

    async def record_ltm_recall(self, latency_ms: float, hit: bool):
        async with self._get_lock():
            self._ltm_recalls.append({"latency_ms": latency_ms, "hit": hit, "ts": time.time()})

    async def record_compaction(self, messages_before: int, messages_after: int):
        async with self._get_lock():
            self._compactions.append({"messages_before": messages_before, "messages_after": messages_after, "ts": time.time()})

    async def get_benchmark_snapshot(self) -> dict[str, Any]:
        """返回性能压测所需的快照数据。"""
        async with self._get_lock():
            total_llm = len(self._llm_calls)
            avg_llm_latency = round(sum(c["latency_ms"] for c in self._llm_calls) / total_llm, 2) if total_llm else 0
            total_tools = len(self._tool_execs)
            tool_success = sum(1 for c in self._tool_execs if c["success"])
            tool_success_rate = round(tool_success / total_tools, 3) if total_tools else 0
            avg_tool_latency = round(sum(c["latency_ms"] for c in self._tool_execs) / total_tools, 2) if total_tools else 0
            total_ltm = len(self._ltm_recalls)
            avg_ltm_latency = round(sum(c["latency_ms"] for c in self._ltm_recalls) / total_ltm, 2) if total_ltm else 0
            ltm_latencies = sorted([c["latency_ms"] for c in self._ltm_recalls])
            return {
                "llm_calls": total_llm,
                "avg_llm_latency_ms": avg_llm_latency,
                "total_tool_execs": total_tools,
                "tool_success_rate": tool_success_rate,
                "avg_tool_latency_ms": avg_tool_latency,
                "circuit_breaker_trips": self._circuit_breaker_trips,
                "total_retries": len(self._retries),
                "degradation_actions": {a: sum(1 for d in self._degradations if d["action"] == a) for a in set(d["action"] for d in self._degradations)},
                "ltm_recalls": total_ltm,
                "avg_ltm_latency_ms": avg_ltm_latency,
                "ltm_latency_p50": round(ltm_latencies[len(ltm_latencies) // 2], 2) if ltm_latencies else 0,
                "ltm_latency_p95": round(ltm_latencies[int(len(ltm_latencies) * 0.95)], 2) if len(ltm_latencies) >= 20 else 0,
                "ltm_latency_p99": round(ltm_latencies[int(len(ltm_latencies) * 0.99)], 2) if len(ltm_latencies) >= 100 else 0,
                "total_tokens": self._total_tokens,
                "success_rate": round(self._success_count / (self._success_count + self._failure_count), 3) if (self._success_count + self._failure_count) else 0,
                "compaction_events": len(self._compactions),
            }

    async def get_metrics(self) -> dict[str, Any]:
        async with self._get_lock():
            total = self._success_count + self._failure_count
            uptime = time.time() - self._start_time
            return {
                "uptime_seconds": round(uptime, 0),
                "total_tasks": total,
                "success_count": self._success_count,
                "failure_count": self._failure_count,
                "success_rate": round(self._success_count / total, 3) if total > 0 else 0,
                "avg_turns_per_task": round(self._total_turns / total, 1) if total > 0 else 0,
                "avg_tokens_per_task": round(self._total_tokens / total, 0) if total > 0 else 0,
                "circuit_breaker_trips": self._circuit_breaker_trips,
                "total_tokens": self._total_tokens,
            }

    async def reset(self):
        async with self._get_lock():
            self._tasks.clear()
            self._total_turns = 0
            self._total_tokens = 0
            self._success_count = 0
            self._failure_count = 0
            self._circuit_breaker_trips = 0
            self._llm_calls.clear()
            self._tool_execs.clear()
            self._retries.clear()
            self._degradations.clear()
            self._ltm_recalls.clear()
            self._compactions.clear()
            self._start_time = time.time()


# 全局默认 MetricsCollector
_metrics = MetricsCollector()


async def get_metrics() -> dict[str, Any]:
    return await _metrics.get_metrics()


def get_collector() -> MetricsCollector:
    return _metrics

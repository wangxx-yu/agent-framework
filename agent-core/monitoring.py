"""轻量级监控 —— 记录任务指标并持久化"""

## 文件职责：运行监控：健康检查、资源使用率等守护进程
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class AgentMetrics:
    total_tasks: int = 0
    successful_tasks: int = 0
    total_turns: int = 0
    total_tokens: int = 0
    circuit_breaker_trips: int = 0
    avg_turns_per_task: float = 0.0
    tasks: list[dict] = field(default_factory=list)

    def record_task(self, task_id: str, success: bool, turns: int, tokens: int):
        self.total_tasks += 1
        if success:
            self.successful_tasks += 1
        self.total_turns += turns
        self.total_tokens += tokens
        self.avg_turns_per_task = self.total_turns / self.total_tasks
        self.tasks.append({
            "task_id": task_id,
            "success": success,
            "turns": turns,
            "tokens": tokens,
            "timestamp": time.time(),
        })
        if len(self.tasks) > 1000:
            self.tasks = self.tasks[-1000:]

    def to_json(self) -> str:
        return json.dumps(self.__dict__, ensure_ascii=False, default=str)

    def save(self, path: Path):
        path.write_text(self.to_json(), encoding="utf-8")


class Monitor:
    """监控门面 —— 聚合 AgentMetrics 和 observability MetricsCollector"""

    def __init__(self, log_dir: str = "./logs"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.metrics = AgentMetrics()

    def record(self, task_id: str, success: bool, turns: int, tokens: int):
        self.metrics.record_task(task_id, success, turns, tokens)

    def record_circuit_breaker_trip(self):
        self.metrics.circuit_breaker_trips += 1

    def get_summary(self) -> dict:
        return {
            "total_tasks": self.metrics.total_tasks,
            "successful_tasks": self.metrics.successful_tasks,
            "success_rate": (
                round(self.metrics.successful_tasks / self.metrics.total_tasks, 3)
                if self.metrics.total_tasks > 0
                else 0
            ),
            "avg_turns_per_task": self.metrics.avg_turns_per_task,
            "total_tokens": self.metrics.total_tokens,
            "circuit_breaker_trips": self.metrics.circuit_breaker_trips,
        }

    def save(self):
        self.metrics.save(self.log_dir / "metrics.json")

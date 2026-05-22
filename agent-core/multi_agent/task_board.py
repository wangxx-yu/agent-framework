"""任务板 —— 自服务任务认领，状态追踪，依赖管理"""

## 文件职责：任务看板：子任务状态追踪、依赖解析与锁定
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

from multi_agent.types import AgentRole, SubTask, TaskStatus


@dataclass
class BoardSummary:
    total: int
    completed: int
    failed: int
    in_progress: int
    pending: int
    blocked: int

    @property
    def progress(self) -> float:
        if self.total == 0:
            return 1.0
        return (self.completed + self.failed + self.blocked) / self.total

    @property
    def is_done(self) -> bool:
        return self.completed + self.failed + self.blocked >= self.total


class TaskBoard:
    """自服务任务板 —— Agent 自主认领 / 完成 / 失败任务"""

    def __init__(self):
        self._tasks: dict[str, SubTask] = {}
        self._lock = asyncio.Lock()

    async def add(self, task: SubTask):
        async with self._lock:
            self._tasks[task.id] = task

    async def add_all(self, tasks: list[SubTask]):
        async with self._lock:
            for t in tasks:
                self._tasks[t.id] = t

    async def claimable(self, role: AgentRole | None = None) -> list[SubTask]:
        """返回当前可认领的任务"""
        async with self._lock:
            available = []
            for t in self._tasks.values():
                if t.status != TaskStatus.PENDING:
                    continue
                if not self._dependencies_satisfied(t):
                    continue
                if role and t.assigned_role and t.assigned_role != role:
                    continue
                available.append(t)
            return available

    async def claim(self, task_id: str, agent_name: str) -> SubTask | None:
        """Agent 认领任务"""
        async with self._lock:
            t = self._tasks.get(task_id)
            if not t or t.status != TaskStatus.PENDING:
                return None
            if not self._dependencies_satisfied(t):
                return None
            t.status = TaskStatus.CLAIMED
            t.assigned_agent = agent_name
            return t

    async def start(self, task_id: str) -> bool:
        async with self._lock:
            t = self._tasks.get(task_id)
            if not t or t.status != TaskStatus.CLAIMED:
                return False
            t.status = TaskStatus.IN_PROGRESS
            return True

    async def complete(self, task_id: str, result: Any = None) -> bool:
        async with self._lock:
            t = self._tasks.get(task_id)
            if not t:
                return False
            t.status = TaskStatus.COMPLETED
            t.result = result
            return True

    async def fail(self, task_id: str, error: str) -> bool:
        async with self._lock:
            t = self._tasks.get(task_id)
            if not t:
                return False
            t.attempts += 1
            if t.attempts < t.max_attempts:
                t.status = TaskStatus.PENDING
                t.error = error
            else:
                t.status = TaskStatus.FAILED
                t.error = error
                self._propagate_blocked_locked(task_id, f"Dependency {task_id} failed: {error}")
            return True

    async def block(self, task_id: str, reason: str) -> bool:
        async with self._lock:
            t = self._tasks.get(task_id)
            if not t:
                return False
            t.status = TaskStatus.BLOCKED
            t.error = reason
            self._propagate_blocked_locked(task_id, reason)
            return True

    def get(self, task_id: str) -> SubTask | None:
        return self._tasks.get(task_id)

    async def all(self) -> list[SubTask]:
        async with self._lock:
            return list(self._tasks.values())

    async def by_status(self, status: TaskStatus) -> list[SubTask]:
        async with self._lock:
            return [t for t in self._tasks.values() if t.status == status]

    async def by_agent(self, agent_name: str) -> list[SubTask]:
        async with self._lock:
            return [t for t in self._tasks.values() if t.assigned_agent == agent_name]

    async def summary(self) -> BoardSummary:
        async with self._lock:
            tasks = list(self._tasks.values())
            return BoardSummary(
                total=len(tasks),
                completed=sum(1 for t in tasks if t.status == TaskStatus.COMPLETED),
                failed=sum(1 for t in tasks if t.status == TaskStatus.FAILED),
                in_progress=sum(1 for t in tasks if t.status == TaskStatus.IN_PROGRESS),
                pending=sum(1 for t in tasks if t.status == TaskStatus.PENDING),
                blocked=sum(1 for t in tasks if t.status == TaskStatus.BLOCKED),
            )

    def _dependencies_satisfied(self, task: SubTask) -> bool:
        for dep_id in task.depends_on:
            dep = self._tasks.get(dep_id)
            if not dep or dep.status != TaskStatus.COMPLETED:
                return False
        return True

    def _propagate_blocked_locked(self, dependency_id: str, reason: str):
        for task in self._tasks.values():
            if dependency_id not in task.depends_on:
                continue
            if task.status in {TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.BLOCKED}:
                continue

            task.status = TaskStatus.BLOCKED
            task.error = f"Blocked by dependency {dependency_id}: {reason}"
            self._propagate_blocked_locked(task.id, task.error)
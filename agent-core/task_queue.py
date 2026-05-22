"""Async task queue with checkpoint/restore and heartbeat monitoring."""

## 文件职责：异步任务队列：检查点保存恢复 + 心跳存活监控
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable


# ── Checkpoint ──────────────────────────────────────────


class TaskState(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class TaskCheckpoint:
    """任务检查点：可序列化的任务状态快照。"""
    task_id: str
    state: TaskState = TaskState.QUEUED
    progress: float = 0.0          # 0.0 - 1.0
    turn_count: int = 0
    budget_used: int = 0
    pending_interrupts: list[dict] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "state": self.state.value,
            "progress": self.progress,
            "turn_count": self.turn_count,
            "budget_used": self.budget_used,
            "pending_interrupts": self.pending_interrupts,
            "metadata": self.metadata,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "TaskCheckpoint":
        return cls(
            task_id=data["task_id"],
            state=TaskState(data.get("state", "queued")),
            progress=data.get("progress", 0.0),
            turn_count=data.get("turn_count", 0),
            budget_used=data.get("budget_used", 0),
            pending_interrupts=data.get("pending_interrupts", []),
            metadata=data.get("metadata", {}),
            created_at=data.get("created_at", time.time()),
            updated_at=data.get("updated_at", time.time()),
        )


# ── Heartbeat ───────────────────────────────────────────


@dataclass
class Heartbeat:
    """心跳信号：任务定期上报自身存活。"""
    task_id: str
    timestamp: float = field(default_factory=time.time)
    progress: float = 0.0
    message: str = ""


class HeartbeatMonitor:
    """心跳监控：追踪任务存活状态，检测僵死任务。"""

    def __init__(self, timeout_seconds: float = 30.0, on_timeout: Callable[[str], None] | None = None):
        self._heartbeats: dict[str, Heartbeat] = {}
        self._timeout = timeout_seconds
        self._on_timeout = on_timeout
        self._monitor_task: asyncio.Task | None = None

    def record(self, task_id: str, progress: float = 0.0, message: str = ""):
        """记录一次心跳。"""
        self._heartbeats[task_id] = Heartbeat(
            task_id=task_id, progress=progress, message=message,
        )

    def is_alive(self, task_id: str) -> bool:
        """检查任务是否仍在心跳窗口内。"""
        hb = self._heartbeats.get(task_id)
        if hb is None:
            return False
        return (time.time() - hb.timestamp) < self._timeout

    def last_seen(self, task_id: str) -> float | None:
        """返回最后心跳时间戳。"""
        hb = self._heartbeats.get(task_id)
        return hb.timestamp if hb else None

    def get_progress(self, task_id: str) -> float:
        """返回任务进度。"""
        hb = self._heartbeats.get(task_id)
        return hb.progress if hb else 0.0

    async def start_monitoring(self, interval: float = 5.0):
        """启动后台监控循环，定期检查僵死任务。"""
        if self._monitor_task is not None:
            return
        async def _loop():
            while True:
                await asyncio.sleep(interval)
                now = time.time()
                dead: list[str] = []
                for tid, hb in list(self._heartbeats.items()):
                    if (now - hb.timestamp) >= self._timeout:
                        dead.append(tid)
                for tid in dead:
                    if self._on_timeout:
                        self._on_timeout(tid)
        self._monitor_task = asyncio.ensure_future(_loop())

    async def stop_monitoring(self):
        if self._monitor_task:
            self._monitor_task.cancel()
            try:
                await self._monitor_task
            except asyncio.CancelledError:
                pass
            self._monitor_task = None

    def stats(self) -> dict:
        now = time.time()
        alive = sum(1 for hb in self._heartbeats.values() if (now - hb.timestamp) < self._timeout)
        return {
            "total_tracked": len(self._heartbeats),
            "alive": alive,
            "stale": len(self._heartbeats) - alive,
        }


# ── Task Queue ──────────────────────────────────────────


@dataclass
class QueuedTask:
    """队列中的任务项。"""
    task_id: str
    coro: Any  # coroutine to execute
    priority: int = 0
    checkpoint: TaskCheckpoint | None = None
    enqueued_at: float = field(default_factory=time.time)


class TaskQueue:
    """异步任务队列：支持优先级调度、检查点持久化、心跳集成。

    用法:
        queue = TaskQueue(checkpoint_dir=Path("./checkpoints"), heartbeat=monitor)
        task_id = await queue.enqueue("task-1", my_coroutine, priority=5)
        await queue.process_all()
    """

    def __init__(
        self,
        checkpoint_dir: Path | None = None,
        heartbeat: HeartbeatMonitor | None = None,
        max_concurrent: int = 5,
    ):
        self._queue: asyncio.PriorityQueue[tuple[int, float, QueuedTask]] = asyncio.PriorityQueue()
        self._checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        self._heartbeat = heartbeat
        self._max_concurrent = max_concurrent
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._results: dict[str, Any] = {}
        self._errors: dict[str, str] = {}
        self._task_states: dict[str, TaskState] = {}
        self._running_tasks: dict[str, asyncio.Task] = {}
        self._lock = asyncio.Lock()

        if self._checkpoint_dir:
            self._checkpoint_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _close_coro(coro: Any) -> None:
        close = getattr(coro, "close", None)
        if callable(close):
            close()

    async def _remove_queued_task(self, task_id: str) -> bool:
        kept: list[tuple[int, float, QueuedTask]] = []
        removed = False

        while not self._queue.empty():
            item = self._queue.get_nowait()
            _, _, queued = item
            if queued.task_id == task_id:
                self._close_coro(queued.coro)
                removed = True
            else:
                kept.append(item)

        for item in kept:
            await self._queue.put(item)
        return removed

    async def enqueue(self, task_id: str, coro, priority: int = 0, checkpoint: TaskCheckpoint | None = None) -> str:
        """入队一个异步任务。"""
        if checkpoint is None:
            checkpoint = TaskCheckpoint(task_id=task_id, state=TaskState.QUEUED)

        task = QueuedTask(task_id=task_id, coro=coro, priority=priority, checkpoint=checkpoint)
        # PriorityQueue: lower priority values come first; use tiebreaker timestamp for FIFO within same priority
        await self._queue.put((-priority, task.enqueued_at, task))

        async with self._lock:
            self._task_states[task_id] = TaskState.QUEUED

        if self._checkpoint_dir:
            await self._save_checkpoint(checkpoint)

        if self._heartbeat:
            self._heartbeat.record(task_id, progress=0.0, message="queued")

        return task_id

    async def process_all(self, *, timeout: float | None = None):
        """处理队列中所有任务（阻塞至队列空）。可指定 timeout（秒）超时。"""
        async def _drain():
            tasks: list[asyncio.Task] = []
            while not self._queue.empty() or tasks:
                # 启动新任务直到达到并发上限
                while not self._queue.empty() and len(tasks) < self._max_concurrent:
                    _, _, queued = await self._queue.get()
                    state = await self.get_state(queued.task_id)
                    if state == TaskState.PAUSED:
                        self._close_coro(queued.coro)
                        continue
                    t = asyncio.ensure_future(self._execute(queued))
                    self._running_tasks[queued.task_id] = t
                    tasks.append(t)

                if not tasks:
                    break

                done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                tasks = list(pending)
                for t in done:
                    for task_id, running in list(self._running_tasks.items()):
                        if running is t:
                            self._running_tasks.pop(task_id, None)
                    if not t.cancelled():
                        exc = t.exception()
                        if exc:
                            # 任务执行异常已记录在 _errors 中
                            pass

        if timeout is not None:
            await asyncio.wait_for(_drain(), timeout=timeout)
        else:
            await _drain()

    async def _execute(self, queued: QueuedTask):
        async with self._semaphore:
            task_id = queued.task_id
            try:
                async with self._lock:
                    if self._task_states.get(task_id) == TaskState.PAUSED:
                        self._close_coro(queued.coro)
                        return

                async with self._lock:
                    self._task_states[task_id] = TaskState.RUNNING

                if self._heartbeat:
                    self._heartbeat.record(task_id, progress=0.1, message="running")

                if queued.checkpoint:
                    queued.checkpoint.state = TaskState.RUNNING
                    queued.checkpoint.updated_at = time.time()

                result = await queued.coro

                async with self._lock:
                    self._results[task_id] = result
                    self._task_states[task_id] = TaskState.COMPLETED

                if queued.checkpoint:
                    queued.checkpoint.state = TaskState.COMPLETED
                    queued.checkpoint.progress = 1.0
                    queued.checkpoint.updated_at = time.time()
                    if self._checkpoint_dir:
                        await self._save_checkpoint(queued.checkpoint)

                if self._heartbeat:
                    self._heartbeat.record(task_id, progress=1.0, message="completed")

            except asyncio.CancelledError:
                async with self._lock:
                    if self._task_states.get(task_id) == TaskState.PAUSED:
                        next_state = TaskState.PAUSED
                    else:
                        next_state = TaskState.CANCELLED
                    self._task_states[task_id] = next_state
                if queued.checkpoint:
                    queued.checkpoint.state = next_state
                    queued.checkpoint.updated_at = time.time()
                    if self._checkpoint_dir:
                        await self._save_checkpoint(queued.checkpoint)
                if self._heartbeat:
                    message = "paused" if next_state == TaskState.PAUSED else "cancelled"
                    self._heartbeat.record(task_id, progress=0.0, message=message)
                raise
            except Exception as exc:
                async with self._lock:
                    self._errors[task_id] = str(exc)
                    self._task_states[task_id] = TaskState.FAILED
                if queued.checkpoint:
                    queued.checkpoint.state = TaskState.FAILED
                    if self._checkpoint_dir:
                        await self._save_checkpoint(queued.checkpoint)
                if self._heartbeat:
                    self._heartbeat.record(task_id, progress=0.0, message=f"failed: {exc}")

    async def get_result(self, task_id: str) -> Any:
        async with self._lock:
            return self._results.get(task_id)

    async def get_error(self, task_id: str) -> str | None:
        async with self._lock:
            return self._errors.get(task_id)

    async def get_state(self, task_id: str) -> TaskState | None:
        async with self._lock:
            return self._task_states.get(task_id)

    async def stats(self) -> dict:
        async with self._lock:
            total = len(self._task_states)
            return {
                "total": total,
                "completed": sum(1 for s in self._task_states.values() if s == TaskState.COMPLETED),
                "failed": sum(1 for s in self._task_states.values() if s == TaskState.FAILED),
                "running": sum(1 for s in self._task_states.values() if s == TaskState.RUNNING),
                "queued": sum(1 for s in self._task_states.values() if s == TaskState.QUEUED),
                "cancelled": sum(1 for s in self._task_states.values() if s == TaskState.CANCELLED),
            }

    # ── Checkpoint persistence ───────────────────────────

    async def _save_checkpoint(self, checkpoint: TaskCheckpoint):
        assert self._checkpoint_dir
        path = self._checkpoint_dir / f"{checkpoint.task_id}.json"
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(
            None,
            lambda: path.write_text(
                json.dumps(checkpoint.to_dict(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            ),
        )

    async def load_checkpoint(self, task_id: str) -> TaskCheckpoint | None:
        """从磁盘加载任务检查点。"""
        if not self._checkpoint_dir:
            return None
        path = self._checkpoint_dir / f"{task_id}.json"
        if not path.exists():
            return None
        loop = asyncio.get_running_loop()
        try:
            data = await loop.run_in_executor(None, lambda: json.loads(path.read_text(encoding="utf-8")))
            return TaskCheckpoint.from_dict(data)
        except (OSError, json.JSONDecodeError):
            return None

    async def resume_from_checkpoint(self, task_id: str, coro_factory: Callable[[TaskCheckpoint], Any]) -> str:
        """从检查点恢复任务：加载状态，用 coro_factory 创建续执行协程。
        PAUSED 状态的任务也可恢复——coro_factory 应基于 checkpoint.progress 从断点继续。
        """
        checkpoint = await self.load_checkpoint(task_id)
        if checkpoint is None:
            raise ValueError(f"Checkpoint not found for task: {task_id}")
        if checkpoint.state in {TaskState.COMPLETED, TaskState.CANCELLED}:
            return task_id  # 已完成，不重新入队

        coro = coro_factory(checkpoint)
        return await self.enqueue(task_id, coro, checkpoint=checkpoint)

    async def pause(self, task_id: str) -> bool:
        """暂停任务：将状态设为 PAUSED 并保存检查点。"""
        async with self._lock:
            if task_id not in self._task_states:
                return False
            if self._task_states[task_id] not in {TaskState.RUNNING, TaskState.QUEUED}:
                return False
            previous_state = self._task_states[task_id]
            self._task_states[task_id] = TaskState.PAUSED
        if previous_state == TaskState.QUEUED:
            await self._remove_queued_task(task_id)
        elif previous_state == TaskState.RUNNING:
            running = self._running_tasks.get(task_id)
            if running is not None:
                running.cancel()
        if self._checkpoint_dir:
            cp = await self.load_checkpoint(task_id) or TaskCheckpoint(task_id=task_id)
            cp.state = TaskState.PAUSED
            cp.updated_at = time.time()
            await self._save_checkpoint(cp)
        if self._heartbeat:
            self._heartbeat.record(task_id, progress=self._heartbeat.get_progress(task_id), message="paused")
        return True

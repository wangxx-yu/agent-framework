"""Multi-agent orchestration."""

## 文件职责：多智能体编排器：任务拆解、分配、执行调度与结果归并
from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from typing import Any

from core.protocols import LLMProvider
from multi_agent.context_isolation import ContextIsolationManager
from multi_agent.error_isolation import AgentExecutionResult, ErrorIsolationExecutor
from multi_agent.message_bus import InMemoryMessageBus
from multi_agent.task_board import TaskBoard
from multi_agent.types import (
    AgentDescriptor,
    AgentRole,
    CollaborationResult,
    SubTask,
    TaskStatus,
)


@dataclass
class OrchestrationConfig:
    max_parallel: int = 5
    agent_timeout: float = 120.0
    max_retries_per_task: int = 2
    enable_review: bool = True


class MultiAgentOrchestrator:
    def __init__(
        self,
        llm: LLMProvider,
        agents: list[AgentDescriptor],
        config: OrchestrationConfig | None = None,
    ):
        self.llm = llm
        self.config = config or OrchestrationConfig()
        self._agents: dict[str, AgentDescriptor] = {agent.name: agent for agent in agents}
        self._bus = InMemoryMessageBus()
        self._contexts = ContextIsolationManager(message_bus=self._bus)
        self._executor = ErrorIsolationExecutor(max_retries=self.config.max_retries_per_task)

    async def run(self, task_description: str, context: dict | None = None) -> CollaborationResult:
        task_id = str(uuid.uuid4())[:8]
        ctx = context or {}

        for agent in self._agents.values():
            self._contexts.create_context(agent)
            if ctx:
                ctx_str = json.dumps(ctx, ensure_ascii=False, default=str)
                self._contexts.get(agent.name).add_message("user", f"Context: {ctx_str}")

        sub_tasks = await self._plan(task_description, ctx)
        if not sub_tasks:
            return CollaborationResult(
                task_id=task_id,
                success=False,
                sub_tasks=[],
                errors=["Planner did not produce any sub-tasks"],
            )

        board = TaskBoard()
        await board.add_all(sub_tasks)

        while not (await board.summary()).is_done:
            progress_made = await self._dispatch_round(board)
            if not progress_made:
                await self._block_stalled_tasks(board)

        results = await board.all()
        final_answer = await self._merge(board, task_description)
        errors = [
            f"{task.id}: {task.error}"
            for task in results
            if task.status in {TaskStatus.FAILED, TaskStatus.BLOCKED} and task.error
        ]

        return CollaborationResult(
            task_id=task_id,
            success=all(task.status == TaskStatus.COMPLETED for task in results),
            sub_tasks=results,
            final_answer=final_answer,
            errors=errors,
            total_turns=sum(task.attempts for task in results),
        )

    async def _plan(self, description: str, ctx: dict) -> list[SubTask]:
        planner = self._find_agent(AgentRole.PLANNER)
        if not planner:
            return self._simple_plan(description)

        planner_context = self._contexts.get(planner.name)
        planner_context.add_message("user", f"Break down this task into sub-tasks:\n{description}")

        prompt = self._planning_prompt(description, ctx)
        response = await self.llm.chat(
            messages=[{"role": "user", "content": prompt}],
            system_prompt=planner.system_prompt,
        )

        content = response["choices"][0]["message"].get("content", "")
        return self._parse_plan(content)

    def _planning_prompt(self, description: str, ctx: dict) -> str:
        agents_desc = "\n".join(
            f"- {agent.name} ({agent.role.value}): {', '.join(agent.capabilities)}"
            for agent in self._agents.values()
        )
        return (
            "Break the task into parallelizable sub-tasks and return JSON only.\n"
            "Each item should contain id, description, optional assigned_role, and optional depends_on.\n\n"
            f"Available agents:\n{agents_desc}\n\n"
            f"Task: {description}\n"
            f"Context: {json.dumps(ctx, ensure_ascii=False, default=str)}"
        )

    def _parse_plan(self, content: str) -> list[SubTask]:
        try:
            start = content.find("[")
            end = content.rfind("]") + 1
            if start != -1 and end > start:
                items = json.loads(content[start:end])
            else:
                items = json.loads(content)
        except json.JSONDecodeError:
            return self._simple_plan(content)

        tasks = []
        for item in items:
            role = None
            if item.get("assigned_role"):
                try:
                    role = AgentRole(item["assigned_role"])
                except ValueError:
                    role = None
            tasks.append(
                SubTask(
                    id=item.get("id", str(uuid.uuid4())[:8]),
                    description=item.get("description", str(item)),
                    assigned_role=role,
                    depends_on=item.get("depends_on", []),
                    max_attempts=2,
                )
            )
        return tasks or self._simple_plan(content)

    def _simple_plan(self, description: str) -> list[SubTask]:
        return [
            SubTask(
                id="task-1",
                description=description,
                assigned_role=AgentRole.EXECUTOR,
            )
        ]

    async def _dispatch_round(self, board: TaskBoard) -> bool:
        executors = self._find_agents(AgentRole.EXECUTOR) or list(self._agents.values())
        claimable = await board.claimable()

        round_tasks: dict[str, Any] = {}
        assigned: list[tuple[str, str]] = []

        for task in claimable:
            if len(round_tasks) >= self.config.max_parallel:
                break
            agent = self._pick_agent(task, executors)
            if not agent:
                continue
            if not await board.claim(task.id, agent.name):
                continue
            await board.start(task.id)
            assigned.append((task.id, agent.name))
            round_tasks[task.id] = self._make_executor(task, agent)

        if not round_tasks:
            return False

        results = await self._executor.execute_all(round_tasks, self.config.agent_timeout)
        for (task_id, agent_name), result in zip(assigned, results):
            await self._handle_result(task_id, agent_name, result, board)
        return True

    def _pick_agent(self, task: SubTask, executors: list[AgentDescriptor]) -> AgentDescriptor | None:
        if task.assigned_role:
            for agent in executors:
                if agent.role == task.assigned_role:
                    return agent
        return executors[0] if executors else None

    def _make_executor(self, task: SubTask, agent: AgentDescriptor):
        context = self._contexts.get(agent.name)

        async def _execute():
            messages = list(context.messages[-10:])
            messages.append({"role": "user", "content": task.description})
            response = await self.llm.chat(messages=messages, system_prompt=agent.system_prompt)
            content = response["choices"][0]["message"].get("content", "")
            context.add_message("user", task.description)
            context.add_message("assistant", content)
            return content

        return _execute

    async def _handle_result(
        self,
        task_id: str,
        agent_name: str,
        result: AgentExecutionResult,
        board: TaskBoard,
    ):
        if result.success and result.output:
            if self.config.enable_review:
                approved = await self._review(task_id, agent_name, result.output, board)
                if approved:
                    await board.complete(task_id, result.output)
                    await self._bus.broadcast(
                        "orchestrator",
                        {
                            "type": "task_complete",
                            "agent": agent_name,
                            "task_id": task_id,
                            "summary": str(result.output)[:200],
                        },
                        exclude=agent_name,
                    )
                else:
                    await board.fail(task_id, "Reviewer rejected the result")
            else:
                await board.complete(task_id, result.output)
            return

        error_msg = result.error or "Unknown error"
        await board.fail(task_id, error_msg)

    async def _review(self, task_id: str, agent_name: str, output: Any, board: TaskBoard) -> bool:
        reviewer = self._find_agent(AgentRole.REVIEWER)
        if not reviewer:
            return True

        task = board.get(task_id)
        prompt = (
            "Review the following task result.\n\n"
            f"Task: {task.description if task else task_id}\n"
            f"Executor: {agent_name}\n"
            f"Output: {str(output)[:1000]}\n\n"
            "Reply PASS or FAIL, optionally with a short reason."
        )

        try:
            response = await self.llm.chat(
                messages=[{"role": "user", "content": prompt}],
                system_prompt=reviewer.system_prompt,
            )
            content = response["choices"][0]["message"].get("content", "")
            return content.strip().upper().startswith("PASS")
        except Exception:
            return True

    async def _merge(self, board: TaskBoard, task_description: str) -> str:
        coordinator = self._find_agent(AgentRole.COORDINATOR)
        if not coordinator:
            return await self._simple_merge(board)

        merged = self._contexts.merge_to_coordinator(coordinator.name)
        prompt = (
            f"Original task: {task_description}\n\n"
            f"Agent outputs:\n{merged}\n\n"
            "Combine the outputs into a final answer."
        )

        try:
            response = await self.llm.chat(
                messages=[{"role": "user", "content": prompt}],
                system_prompt=coordinator.system_prompt,
            )
            return response["choices"][0]["message"].get("content", "")
        except Exception:
            return await self._simple_merge(board)

    async def _simple_merge(self, board: TaskBoard) -> str:
        parts = []
        for task in await board.all():
            if task.status == TaskStatus.COMPLETED and task.result:
                parts.append(f"[{task.id}] {str(task.result)[:300]}")
        return "\n\n".join(parts) if parts else "No results"

    async def _block_stalled_tasks(self, board: TaskBoard):
        for task in await board.by_status(TaskStatus.PENDING):
            unresolved = []
            for dep_id in task.depends_on:
                dep = board.get(dep_id)
                if dep is None:
                    unresolved.append(f"{dep_id}(missing)")
                else:
                    unresolved.append(f"{dep_id}({dep.status.value})")

            if unresolved:
                reason = "No executable tasks remain; unresolved dependencies: " + ", ".join(unresolved)
            else:
                reason = "No executable tasks remain for this task"
            await board.block(task.id, reason)

    def _find_agent(self, role: AgentRole) -> AgentDescriptor | None:
        for agent in self._agents.values():
            if agent.role == role:
                return agent
        return None

    def _find_agents(self, role: AgentRole) -> list[AgentDescriptor]:
        return [agent for agent in self._agents.values() if agent.role == role]

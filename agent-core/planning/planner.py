"""计划器 —— Plan → Execute → Verify → Replan"""

## 文件职责：任务规划器：将复杂目标拆解为有序子步骤
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from enum import Enum

from core.llm import LLMClient


class StepStatus(Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class PlanStep:
    id: str
    description: str
    depends_on: list[str] = field(default_factory=list)
    status: StepStatus = StepStatus.PENDING
    result: str | None = None
    attempts: int = 0
    max_attempts: int = 3


@dataclass
class TaskPlan:
    goal: str
    steps: list[PlanStep]
    created_at: float = field(default_factory=time.time)

    def format_for_prompt(self) -> str:
        """将任务计划序列化为可注入 system prompt 的文本。"""
        lines = [f"任务目标：{self.goal}", "执行步骤："]
        for step in self.steps:
            deps = f"（依赖：{', '.join(step.depends_on)}）" if step.depends_on else ""
            lines.append(f"  [{step.id}] {step.description}{deps}")
        return "\n".join(lines)


class Planner:
    def __init__(self, llm: LLMClient):
        self.llm = llm
        self.current_plan: TaskPlan | None = None

    async def create_plan(self, goal: str, context: str) -> TaskPlan:
        prompt = (
            f"目标：{goal}\n上下文：{context}\n\n"
            "将目标分解为 3-7 个可验证的步骤。输出 JSON：\n"
            '{"steps": [{"id": "step_1", "description": "...", "depends_on": []}]}'
        )
        response = await self.llm.chat(
            messages=[{"role": "user", "content": prompt}],
            system_prompt="你是任务规划器，输出纯净 JSON。",
        )
        content = response["choices"][0]["message"]["content"]
        steps = self._parse_plan_steps(goal, content)
        self.current_plan = TaskPlan(goal=goal, steps=steps)
        return self.current_plan

    async def verify_step(self, step: PlanStep, result: str) -> tuple[bool, str]:
        prompt = (
            f"步骤：{step.description}\n执行结果：{result}\n\n"
            "该步骤是否成功完成？回答 YES 或 NO，并给出一句话理由。"
        )
        response = await self.llm.chat(
            messages=[{"role": "user", "content": prompt}],
            system_prompt="你是严格的验证器。",
        )
        text = response["choices"][0]["message"]["content"]
        return text.strip().upper().startswith("YES"), text

    def get_next_step(self) -> PlanStep | None:
        if not self.current_plan:
            return None
        completed = {s.id for s in self.current_plan.steps if s.status == StepStatus.COMPLETED}
        for step in self.current_plan.steps:
            if step.status == StepStatus.PENDING:
                if all(d in completed for d in step.depends_on):
                    return step
        return None

    def _parse_plan_steps(self, goal: str, content: str) -> list[PlanStep]:
        try:
            data = self._extract_json_payload(content)
            raw_steps = data.get("steps", [])
            if not isinstance(raw_steps, list) or not raw_steps:
                raise ValueError("Missing steps")
        except (json.JSONDecodeError, TypeError, ValueError):
            return [PlanStep(id="step_1", description=goal)]

        steps: list[PlanStep] = []
        for index, raw_step in enumerate(raw_steps, start=1):
            if not isinstance(raw_step, dict):
                continue
            description = str(raw_step.get("description") or "").strip()
            if not description:
                description = f"Complete step {index} for: {goal}"
            depends_on = raw_step.get("depends_on") or []
            if not isinstance(depends_on, list):
                depends_on = []
            steps.append(
                PlanStep(
                    id=str(raw_step.get("id") or f"step_{index}"),
                    description=description,
                    depends_on=[str(item) for item in depends_on],
                    status=self._coerce_status(raw_step.get("status")),
                    result=raw_step.get("result"),
                    attempts=int(raw_step.get("attempts", 0) or 0),
                    max_attempts=int(raw_step.get("max_attempts", 3) or 3),
                )
            )
        return steps or [PlanStep(id="step_1", description=goal)]

    @staticmethod
    def _extract_json_payload(content: str) -> dict:
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", content, flags=re.DOTALL)
            if fenced:
                return json.loads(fenced.group(1))
            start = content.find("{")
            end = content.rfind("}")
            if start == -1 or end == -1 or end <= start:
                raise
            return json.loads(content[start : end + 1])

    @staticmethod
    def _coerce_status(value) -> StepStatus:
        if isinstance(value, StepStatus):
            return value
        if isinstance(value, str):
            normalized = value.strip().lower()
            for status in StepStatus:
                if status.value == normalized:
                    return status
        return StepStatus.PENDING

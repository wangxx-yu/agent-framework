"""Skill orchestration helpers."""

## 文件职责：技能清单管理：技能的注册、加载与描述解析
from __future__ import annotations

import json
import random
from typing import Any

from core.llm import LLMClient
from memory.learning_loop import LearningLoop, Skill


class SkillOrchestrator:
    """Resolve skill dependencies and execute skills in dependency order."""

    def __init__(self, learning_loop: LearningLoop, llm: LLMClient | None = None):
        self.learning_loop = learning_loop
        self.llm = llm

    def resolve_canary(self, skill_name: str) -> Skill:
        """灰度发布路由：检查 skill_name 的 canary 变体，按百分比分流。"""
        base = self.learning_loop.skills.get(skill_name)
        if base is None:
            raise KeyError(f"Skill not found: {skill_name}")
        for candidate_name, candidate in self.learning_loop.skills.items():
            if candidate_name == skill_name:
                continue
            if candidate_name.startswith(skill_name + "_") and candidate.canary_pct > 0:
                if random.random() * 100 < candidate.canary_pct:
                    return candidate
        return base

    def resolve_chain(self, skill_names: list[str]) -> list[Skill]:
        ordered_names: list[str] = []
        seen: set[str] = set()

        for name in skill_names:
            for dep_name in self.learning_loop.resolve_dependencies(name):
                if dep_name in seen:
                    continue
                seen.add(dep_name)
                ordered_names.append(dep_name)

        return [self.learning_loop.skills[name] for name in ordered_names if name in self.learning_loop.skills]

    def match_by_task(self, task: str) -> Skill | None:
        return self.learning_loop.match(task)

    async def select_by_llm(self, task: str, context: str = "") -> list[str]:
        if not self.llm:
            return []

        skills_desc = []
        for name, skill in self.learning_loop.skills.items():
            dep_info = f" (depends on: {', '.join(skill.requires)})" if skill.requires else ""
            skills_desc.append(f"- {name}: {skill.description}{dep_info}")

        prompt = (
            f"Task: {task}\nContext: {context}\n\n"
            f"Available skills:\n{chr(10).join(skills_desc)}\n\n"
            'Return JSON only: {"skills": ["skill_name_1", "skill_name_2"]}'
        )
        response = await self.llm.chat(
            messages=[{"role": "user", "content": prompt}],
            system_prompt="You select the most appropriate skills for a task. Return JSON only.",
        )
        data = json.loads(response["choices"][0]["message"]["content"])
        return data.get("skills", [])

    def execute_chain(self, skill_names: list[str], input_data: dict) -> dict[str, Any]:
        chain = self.resolve_chain(skill_names)
        results = {}
        current_data = dict(input_data)

        for skill in chain:
            result = self._execute_single(skill, current_data)
            results[skill.name] = result
            if skill.output_schema:
                for key in skill.output_schema:
                    if key in result:
                        current_data[key] = result[key]

        return results

    def _execute_single(self, skill: Skill, data: dict) -> dict:
        output = {"skill": skill.name, "completed": True}
        for step in skill.steps:
            output[f"step_{step}"] = f"executed: {step}"
        return output

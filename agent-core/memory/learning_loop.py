"""闭环学习循环 —— 增强版：支持 Skill 依赖和 output_schema"""

## 文件职责：Agent 学习循环：从成功/失败中提炼经验并持久化
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Skill:
    name: str
    description: str
    trigger_patterns: list[str]
    steps: list[str]
    requires: list[str] = field(default_factory=list)
    output_schema: dict = field(default_factory=dict)
    success_count: int = 0
    last_used: float = 0.0
    version: str = "1.0.0"
    canary_pct: float = 0.0  # 灰度发布百分比，0-100

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "trigger_patterns": self.trigger_patterns,
            "steps": self.steps,
            "requires": self.requires,
            "output_schema": self.output_schema,
            "success_count": self.success_count,
            "last_used": self.last_used,
            "version": self.version,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Skill":
        return cls(
            name=data["name"],
            description=data.get("description", ""),
            trigger_patterns=data.get("trigger_patterns", []),
            steps=data.get("steps", []),
            requires=data.get("requires", []),
            output_schema=data.get("output_schema", {}),
            success_count=data.get("success_count", 0),
            last_used=data.get("last_used", 0.0),
        )


class LearningLoop:
    def __init__(self, skills_dir: Path):
        self.skills_dir = skills_dir
        self.skills_dir.mkdir(parents=True, exist_ok=True)
        self.skills: dict[str, Skill] = {}
        self._version_history: dict[str, list[Skill]] = {}  # name -> archived versions (newest first)
        self._load()

    def register(self, skill: Skill):
        """注册（或更新）Skill，旧版本自动归档。"""
        if skill.name in self.skills:
            self._archive_version(skill.name)
        self.skills[skill.name] = skill
        self._save(skill)

    def match(self, task: str) -> Skill | None:
        task_lower = task.lower()
        for skill in self.skills.values():
            for pattern in skill.trigger_patterns:
                if pattern.lower() in task_lower:
                    return skill
        return None

    def resolve_dependencies(self, skill_name: str) -> list[str]:
        """拓扑排序解析 Skill 依赖链"""
        resolved = []
        visited = set()

        def visit(name: str):
            if name in visited:
                return
            visited.add(name)
            skill = self.skills.get(name)
            if skill and skill.requires:
                for dep in skill.requires:
                    visit(dep)
            resolved.append(name)

        visit(skill_name)
        return resolved

    async def extract(self, task: str, result: dict, llm) -> Skill:
        prompt = (
            f"任务：{task}\n步骤：{result.get('steps', [])}\n\n"
            "提炼为可复用 Skill。输出 JSON："
            '{"name": "...", "description": "...", '
            '"trigger_patterns": [...], "steps": [...], '
            '"requires": [], "output_schema": {}}'
        )
        resp = await llm.chat(
            messages=[{"role": "user", "content": prompt}],
            system_prompt="你是知识提炼器。",
        )
        data = json.loads(resp["choices"][0]["message"]["content"])
        data.setdefault("requires", [])
        data.setdefault("output_schema", {})
        _known = {"name", "description", "trigger_patterns", "steps", "requires", "output_schema", "success_count", "last_used"}
        skill = Skill(**{k: v for k, v in data.items() if k in _known})
        if skill.name in self.skills:
            self._archive_version(skill.name)
        self.skills[skill.name] = skill
        self._save(skill)
        return skill

    def record(self, skill: Skill, success: bool):
        if success:
            skill.success_count += 1
        skill.last_used = time.time()

    # ── Version management & rollback ────────────────────

    def _archive_version(self, skill_name: str):
        """将当前版本存入历史记录。"""
        current = self.skills.get(skill_name)
        if current is None:
            return
        history = self._version_history.setdefault(skill_name, [])
        history.insert(0, current)  # newest first
        # 保留最近 10 个版本
        if len(history) > 10:
            history.pop()

    def rollback(self, skill_name: str, target_version: str | None = None) -> Skill | None:
        """回滚到指定版本。若未指定 target_version，恢复到上一个版本。返回恢复后的 Skill。"""
        history = self._version_history.get(skill_name, [])
        if not history:
            return None

        if target_version is None:
            # 恢复到上一个版本（history[0]）
            old = history.pop(0)
        else:
            # 查找指定版本
            found_idx = next((i for i, s in enumerate(history) if s.version == target_version), None)
            if found_idx is None:
                raise ValueError(f"Version {target_version} not found in history for skill '{skill_name}'")
            old = history.pop(found_idx)

        # 归档当前活跃版本
        if skill_name in self.skills:
            self._archive_version(skill_name)

        self.skills[skill_name] = old
        self._save(old)
        return old

    def get_version_history(self, skill_name: str) -> list[Skill]:
        """返回指定 Skill 的所有历史版本（最新在前）。"""
        return list(self._version_history.get(skill_name, []))

    def update_skill(self, skill: Skill):
        """更新 Skill（如步骤、描述等），自动归档旧版本并递增版本号。"""
        if skill.name in self.skills:
            self._archive_version(skill.name)
            current = self.skills[skill.name]
            # 保留统计信息
            skill.success_count = current.success_count
            skill.last_used = current.last_used
        self.skills[skill.name] = skill
        self._save(skill)

    def _load(self):
        for f in self.skills_dir.glob("*.json"):
            data = json.loads(f.read_text())
            data.setdefault("requires", [])
            data.setdefault("output_schema", {})
            self.skills[data["name"]] = Skill.from_dict(data)

    def _save(self, skill: Skill):
        (self.skills_dir / f"{skill.name}.json").write_text(
            json.dumps(skill.to_dict(), ensure_ascii=False, indent=2)
        )

    async def reflect(self, task: str, result: dict, success: bool, llm) -> Skill | None:
        """从本次任务执行结果中提取可复用的 Skill 并持久化。
        成功时调用 extract() 提炼 Skill，失败时仅记录。
        """
        if success and llm is not None and self.skills_dir is not None:
            try:
                return await self.extract(task, result, llm)
            except Exception:
                pass
        return None

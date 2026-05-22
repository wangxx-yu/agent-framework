"""Spec Lock —— 每次执行前锚定到初始规范，防止上下文漂移"""

## 文件职责：规约锁定：防止 Agent 偏离既定计划的自检机制
from __future__ import annotations

import json
from pathlib import Path


class SpecLock:
    def __init__(self, spec_file: Path | None = None):
        self.spec_file = spec_file
        self._constraints: dict[str, str] = {}

    def define(self, key: str, value):
        self._constraints[key] = json.dumps(value, ensure_ascii=False, default=str)

    def inject(self, prompt: str) -> str:
        if not self._constraints:
            return prompt
        spec_text = "\n".join(f"- {k}: {v}" for k, v in self._constraints.items())
        return f"[硬性约束]\n{spec_text}\n\n[当前任务]\n{prompt}"

    def save(self):
        if self.spec_file:
            self.spec_file.write_text(json.dumps(self._constraints, ensure_ascii=False))

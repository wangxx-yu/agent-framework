"""Prompt 管理器 —— 模版文件加载、变量替换、版本号追踪

职责：将 system_prompt 从 Python 源码中解耦到外部文件，支持：
1. 从 prompts/ 目录加载 .txt 模版
2. 变量替换（{model} → 实际模型名）
3. 版本号追踪（文件 hash），变更时可检测
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path


@dataclass
class PromptTemplate:
    name: str
    version: str  # SHA256 前 8 位
    content: str
    file_path: Path

    def render(self, **variables: str) -> str:
        """替换模版中的 {var} 占位符。"""
        result = self.content
        for key, value in variables.items():
            result = result.replace(f"{{{key}}}", value)
        return result


class PromptManager:
    """管理多个 prompt 模版，支持版本追踪和回滚。"""

    def __init__(self, prompts_dir: str | Path = "prompts"):
        self.prompts_dir = Path(prompts_dir)
        self._templates: dict[str, PromptTemplate] = {}
        self._history: dict[str, list[str]] = {}  # name → [old_versions...]

    def load(self, name: str) -> PromptTemplate:
        """加载并缓存一个 prompt 模版。name 不含 .txt 后缀。"""
        file_path = self.prompts_dir / f"{name}.txt"
        if not file_path.exists():
            raise FileNotFoundError(f"Prompt template not found: {file_path}")

        content = file_path.read_text(encoding="utf-8")
        file_hash = hashlib.sha256(content.encode()).hexdigest()[:8]

        # 版本变更追踪
        if name in self._templates:
            old = self._templates[name]
            if old.version != file_hash:
                self._history.setdefault(name, []).append(old.version)

        template = PromptTemplate(
            name=name,
            version=file_hash,
            content=content,
            file_path=file_path,
        )
        self._templates[name] = template
        return template

    def get(self, name: str) -> PromptTemplate:
        """获取已加载的模版，未加载则自动加载。"""
        if name not in self._templates:
            return self.load(name)
        return self._templates[name]

    def render(self, name: str, **variables: str) -> str:
        """加载并渲染指定模版。"""
        template = self.get(name)
        return template.render(**variables)

    def get_version(self, name: str) -> str:
        """获取当前加载的模版版本。"""
        return self._templates[name].version if name in self._templates else "not_loaded"

    def list_templates(self) -> list[str]:
        """列出 prompts/ 目录下所有可用模版。"""
        return [
            p.stem for p in self.prompts_dir.glob("*.txt")
        ]
"""集中配置管理 —— 环境变量、工具注册、权限规则的单一入口。

文件中所有读取环境变量的逻辑统一于此，main.py / server_launcher.py / core/llm.py 不再各自 os.getenv。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from permissions.engine import Decision, PermissionEngine
from prompts.prompt_manager import PromptManager
from tools import (
    BashTool,
    FileEditTool,
    FileReadTool,
    GlobTool,
    GrepTool,
    ToolRegistry,
)


@dataclass
class Config:
    """集中配置，从环境变量和 .env 读取所有配置项。"""

    # ── LLM ──────────────────────────────────────────────
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_api_key: str = ""
    llm_model: str = "deepseek-chat"
    llm_fallback_model: str = ""

    # ── Agent loop ───────────────────────────────────────
    max_turns: int = 100
    token_budget: int = 200_000

    # ── Server ───────────────────────────────────────────
    host: str = "0.0.0.0"
    port: int = 8080
    reload: bool = False

    # ── Working directory ────────────────────────────────
    cwd: str = ""

    # ── Features ─────────────────────────────────────────
    enable_cache: bool = True
    enable_sqlite: bool = False
    tenant_id: str = ""

    # ── Factory ──────────────────────────────────────────

    @classmethod
    def from_env(cls, override: dict | None = None) -> Config:
        """从环境变量构造 Config，可通过 override dict 显式改写。

        load_dotenv() 会从 .env 文件加载环境变量（若存在），已存在的环境变量不会被覆盖。
        """
        load_dotenv()

        cwd = str(Path.cwd())

        config = cls(
            llm_base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1"),
            llm_api_key=os.getenv("LLM_API_KEY", ""),
            llm_model=os.getenv("LLM_MODEL", "deepseek-chat"),
            llm_fallback_model=os.getenv("LLM_FALLBACK_MODEL", ""),
            max_turns=int(os.getenv("MAX_TURNS", "100")),
            token_budget=int(os.getenv("TOKEN_BUDGET", "200000")),
            tenant_id=os.getenv("TENANT_ID", ""),
            cwd=cwd,
        )

        if override:
            for key, value in override.items():
                if hasattr(config, key):
                    setattr(config, key, value)

        return config

    # ── Builders ─────────────────────────────────────────

    def build_tools(self) -> ToolRegistry:
        """构建默认工具注册表。"""
        registry = ToolRegistry()
        registry.register(BashTool(cwd=self.cwd))
        registry.register(FileReadTool(root_dir=self.cwd))
        registry.register(FileEditTool(root_dir=self.cwd))
        registry.register(GlobTool(root_dir=self.cwd))
        registry.register(GrepTool())
        return registry

    @staticmethod
    def build_permissions() -> PermissionEngine:
        """构建默认权限引擎。"""
        engine = PermissionEngine()
        engine.add_rule("file_read", Decision.ALLOW)
        engine.add_rule("glob", Decision.ALLOW)
        engine.add_rule("grep", Decision.ALLOW)
        engine.add_rule("file_edit", Decision.ASK)
        engine.add_rule("bash", Decision.ALLOW)
        return engine

    def build_system_prompt(self) -> str:
        """生成默认 system_prompt，优先从 prompts/ 模版文件加载，回退到硬编码。"""
        try:
            pm = PromptManager()
            return pm.render("default_system", model=self.llm_model)
        except Exception:
            return (
                f"你是 {self.llm_model}，运行在 winAgent 框架中。你可以：\n"
                "1. 使用 file_read 读取文件内容\n"
                "2. 使用 file_edit 编辑文件\n"
                "3. 使用 glob 查找文件\n"
                "4. 使用 grep 搜索文件内容\n"
                "5. 使用 bash 执行命令\n\n"
                "工具选择要求：列出/查找文件时调用 glob；读取文件时调用 file_read；"
                "搜索代码或关键字时调用 grep；明确要求修改文件时调用 file_edit。\n\n"
                "请给出清晰、准确的回答，执行操作前先说明你的意图。"
            )

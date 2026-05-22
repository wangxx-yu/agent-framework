"""main.py —— Agent Core 入口，支持交互模式和工作流模式"""

## 文件职责：应用入口：命令行参数解析与启动流程
from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

from agent_loop import AgentLoop, QueryConfig
from caching.semantic_cache import SemanticCache
from config import Config
from context_enricher import ContextEnricher, StaticContextProvider
from core.context import SessionContext
from core.llm import LLMClient
from interrupts.interrupt import InterruptHandler
from monitoring import Monitor
from permissions.strategies.auto import AutoApproveStrategy
from storage.sqlite_store import SqliteMessageStore


def configure_stdio() -> None:
    """Make CLI output safe on Windows consoles with legacy encodings."""
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


async def interactive_mode(agent: AgentLoop):
    print("=" * 60)
    print(" Agent Core — winAgent 核心骨架")
    print(" 输入任务描述开始对话，输入 exit 退出")
    print("=" * 60)

    while True:
        try:
            try:
                user_input = input("\n> ").strip()
            except KeyboardInterrupt:
                print("\n[中断]")
                continue

            if not user_input:
                continue
            if user_input.lower() == "exit":
                break

            print("\nAgent 思考中...\n")
            try:
                async for event in agent.run(user_input):
                    if event["type"] == "tool_results":
                        for r in event.get("results", []):
                            status = "OK" if getattr(r, "success", True) else "FAIL"
                            tool_name = getattr(r, "tool_name", "unknown")
                            print(f"  [{status}] {tool_name}")
                    elif event["type"] == "interrupt":
                        intr = event["interrupt"]
                        answer = input(f"\n[中断] {intr['message']} [y/N] ")
                        agent.resume_with_decision(intr["interrupt_id"], answer.lower() == "y")
                    elif event["type"] == "done":
                        print(f"\n{event['content']}")
                    elif event["type"] == "error":
                        print(f"\nError: {event['message']}")
            except KeyboardInterrupt:
                print("\n[中断]")
                agent.abort()
        except EOFError:
            break
        except KeyboardInterrupt:
            print("\n[中断]")
            agent.abort()
        except Exception as e:
            print(f"\n[异常] {e}")


async def main():
    parser = argparse.ArgumentParser(description="Agent Core v2.0")
    parser.add_argument("--cwd", default=str(Path.cwd()), help="工作目录")
    parser.add_argument("--max-turns", type=int, default=None, help="最大轮数（覆盖环境变量）")
    parser.add_argument("--token-budget", type=int, default=None, help="Token 预算（覆盖环境变量）")
    parser.add_argument("--enable-cache", action="store_true", help="启用语义缓存（默认已启用）")
    parser.add_argument("--no-cache", action="store_true", dest="disable_cache", help="禁用语义缓存")
    parser.add_argument("--enable-sqlite", action="store_true", help="启用 SQLite 持久化存储")
    parser.add_argument("--tenant-id", default="", help="租户 ID（多租户隔离用）")
    args = parser.parse_args()

    # CLI 参数覆盖环境变量
    overrides: dict = {"cwd": args.cwd}
    if args.max_turns is not None:
        overrides["max_turns"] = args.max_turns
    if args.token_budget is not None:
        overrides["token_budget"] = args.token_budget
    if args.enable_cache:
        overrides["enable_cache"] = True
    if args.disable_cache:
        overrides["enable_cache"] = False
    if args.enable_sqlite:
        overrides["enable_sqlite"] = True
    if args.tenant_id:
        overrides["tenant_id"] = args.tenant_id

    cfg = Config.from_env(override=overrides)

    # 构建 LLM
    cache = SemanticCache() if cfg.enable_cache else None
    llm = LLMClient(
        cache=cache,
        api_key=cfg.llm_api_key,
        base_url=cfg.llm_base_url,
        model=cfg.llm_model,
        fallback_model=cfg.llm_fallback_model or None,
    )

    # 构建会话上下文
    ctx = SessionContext(
        session_id=f"session_{os.urandom(4).hex()}",
        project_root=cfg.cwd,
        original_cwd=cfg.cwd,
    )

    # 构建依赖
    tools = cfg.build_tools()
    permissions = cfg.build_permissions()
    interrupt_handler = InterruptHandler()
    monitor = Monitor()

    # 可选的 SQLite 持久化
    message_store = SqliteMessageStore() if cfg.enable_sqlite else None

    # 上下文增强器
    enricher = ContextEnricher()
    enricher.add_provider(StaticContextProvider({
        "working_dir": cfg.cwd,
        "python_version": sys.version.split()[0],
    }))

    agent = AgentLoop(
        config=QueryConfig(
            cwd=cfg.cwd,
            system_prompt=cfg.build_system_prompt(),
            max_turns=cfg.max_turns,
            token_budget=cfg.token_budget,
            tenant_id=cfg.tenant_id,
        ),
        llm=llm,
        tools=tools,
        permissions=permissions,
        ctx=ctx,
        interrupt_handler=interrupt_handler,
        message_store=message_store,
        context_enricher=enricher,
        monitor=monitor,
        permission_strategy=AutoApproveStrategy(),
    )

    await interactive_mode(agent)


def main_cli():
    """pip install -e . 后的 CLI 入口"""
    configure_stdio()
    asyncio.run(main())


if __name__ == "__main__":
    configure_stdio()
    asyncio.run(main())

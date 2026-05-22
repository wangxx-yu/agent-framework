"""server_launcher.py —— 启动 FastAPI 服务端"""

## 文件职责：服务器启动器：解析命令行参数，创建 FastAPI 应用并启动
from __future__ import annotations

import argparse
import sys
from api.server import create_app
from caching.semantic_cache import SemanticCache
from config import Config
from context_enricher import ContextEnricher, StaticContextProvider
from core.llm import LLMClient
from interrupts.interrupt import InterruptHandler
from storage.sqlite_store import SqliteMessageStore


def main():
    parser = argparse.ArgumentParser(description="WinAgent API Server")
    parser.add_argument("--host", default="0.0.0.0", help="监听地址")
    parser.add_argument("--port", type=int, default=8080, help="监听端口")
    parser.add_argument("--reload", action="store_true", help="开发模式热重载")
    parser.add_argument("--enable-cache", action="store_true", help="启用语义缓存（默认已启用）")
    parser.add_argument("--no-cache", action="store_true", dest="disable_cache", help="禁用语义缓存")
    parser.add_argument("--enable-sqlite", action="store_true", help="启用 SQLite 持久化")
    parser.add_argument("--tenant-id", default="", help="租户 ID（多租户隔离用）")
    parser.add_argument("--token-budget", type=int, default=None, help="Token 预算（覆盖环境变量）")
    args = parser.parse_args()

    overrides: dict = {
        "host": args.host,
        "port": args.port,
        "reload": args.reload,
        "enable_sqlite": args.enable_sqlite,
    }
    if args.enable_cache:
        overrides["enable_cache"] = True
    if args.disable_cache:
        overrides["enable_cache"] = False
    if args.tenant_id:
        overrides["tenant_id"] = args.tenant_id
    if args.token_budget is not None:
        overrides["token_budget"] = args.token_budget
    cfg = Config.from_env(override=overrides)

    llm = LLMClient(
        cache=SemanticCache() if cfg.enable_cache else None,
        api_key=cfg.llm_api_key,
        base_url=cfg.llm_base_url,
        model=cfg.llm_model,
        fallback_model=cfg.llm_fallback_model or None,
    )
    tools = cfg.build_tools()
    permissions = cfg.build_permissions()
    interrupt_handler = InterruptHandler()

    enricher = ContextEnricher()
    enricher.add_provider(StaticContextProvider({
        "working_dir": cfg.cwd,
        "python_version": sys.version.split()[0],
    }))

    message_store = SqliteMessageStore() if cfg.enable_sqlite else None

    app = create_app(
        llm, tools, permissions,
        cwd=cfg.cwd,
        interrupt_handler=interrupt_handler,
        context_enricher=enricher,
        message_store=message_store,
        token_budget=cfg.token_budget,
        tenant_id=cfg.tenant_id,
    )

    import uvicorn
    uvicorn.run(app, host=cfg.host, port=cfg.port, reload=cfg.reload)


if __name__ == "__main__":
    main()

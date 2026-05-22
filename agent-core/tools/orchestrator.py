from __future__ import annotations

## 文件职责：工具编排器：将多个工具调用组合为依赖图并依序执行

import asyncio
import json

from tools.base import ToolResult


class ToolOrchestrator:
    async def execute(self, tool_calls: list[dict], registry) -> list[ToolResult]:
        async def run_one(tc: dict) -> ToolResult:
            name = tc["function"]["name"]
            tool = registry.get(name)
            if not tool:
                return ToolResult(success=False, data=None, error=f"Unknown tool: {name}")

            try:
                args = json.loads(tc["function"]["arguments"])
                return await tool.call(args)
            except Exception as exc:
                return ToolResult(success=False, data=None, error=str(exc))

        return await asyncio.gather(*(run_one(tc) for tc in tool_calls))

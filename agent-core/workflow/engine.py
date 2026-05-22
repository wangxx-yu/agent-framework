"""工作流引擎 —— 解析并执行工作流定义"""

## 文件职责：工作流引擎：YAML 驱动的工作流解析与步骤编排执行
from __future__ import annotations

import asyncio
from copy import deepcopy
from typing import Any

from tools.registry import ToolRegistry
from workflow.schema import (
    ConditionStep,
    ForEachStep,
    ParallelStep,
    StepType,
    ToolStep,
    WorkflowDefinition,
    WorkflowStep,
)


class WorkflowContext:
    """工作流执行上下文 —— 在步骤间传递数据"""

    def __init__(self, inputs: dict[str, Any] | None = None):
        self.data: dict[str, Any] = inputs or {}
        self.step_results: dict[str, Any] = {}
        self._history: list[dict] = []

    def set(self, key: str, value: Any):
        parts = key.split(".")
        current = self.data
        for part in parts[:-1]:
            if part not in current:
                current[part] = {}
            current = current[part]
        current[parts[-1]] = value

    def get(self, key: str, default: Any = None) -> Any:
        parts = key.split(".")
        if len(parts) >= 2 and parts[0] in self.step_results:
            current = self.step_results[parts[0]]
            for part in parts[1:]:
                if isinstance(current, dict):
                    current = current.get(part)
                else:
                    return default
                if current is None:
                    return default
            return current
        current = self.data
        for part in parts:
            if isinstance(current, dict):
                current = current.get(part)
            else:
                return default
            if current is None:
                return default
        return current

    def record_step(self, step_id: str, result: Any):
        self.step_results[step_id] = result
        self._history.append({"step_id": step_id, "result": result})

    def clone(self) -> "WorkflowContext":
        cloned = WorkflowContext(deepcopy(self.data))
        cloned.step_results = deepcopy(self.step_results)
        cloned._history = list(self._history)
        return cloned


class WorkflowEngine:
    """工作流引擎 —— 解析工作流定义并调用注册的工具"""

    def __init__(self, tools: ToolRegistry):
        self.tools = tools

    async def execute(self, wf: WorkflowDefinition, context: dict | None = None) -> WorkflowContext:
        ctx = WorkflowContext({**wf.inputs, **(context or {})})
        await self._execute_steps(wf.steps, ctx)
        return ctx

    async def _execute_steps(self, steps: list[WorkflowStep], ctx: WorkflowContext):
        for step in steps:
            await self._execute_step(step, ctx)

    async def _execute_step(self, step: WorkflowStep, ctx: WorkflowContext):
        if step.type == StepType.TOOL:
            await self._execute_tool(step.tool, ctx)
        elif step.type == StepType.CONDITION:
            await self._execute_condition(step.condition, ctx)
        elif step.type == StepType.PARALLEL:
            await self._execute_parallel(step.parallel, ctx)
        elif step.type == StepType.FOREACH:
            await self._execute_foreach(step.foreach, ctx)

    async def _execute_tool(self, tool_step: ToolStep, ctx: WorkflowContext):
        tool = self.tools.get(tool_step.tool)
        if not tool:
            raise ValueError(f"未知工具: {tool_step.tool} (步骤: {tool_step.id})")

        resolved_params = self._resolve_params(tool_step.params, ctx)
        last_error = None

        for _ in range(tool_step.retry):
            try:
                result = await asyncio.wait_for(tool.call(resolved_params), timeout=tool_step.timeout)
                ctx.record_step(
                    tool_step.id,
                    {
                        "success": result.success,
                        "data": result.data,
                        "error": result.error,
                    },
                )
                if not result.success and tool_step.on_failure != "skip":
                    if tool_step.on_failure == "abort":
                        raise RuntimeError(f"步骤 {tool_step.id} 失败: {result.error}")
                return
            except asyncio.TimeoutError:
                last_error = f"步骤 {tool_step.id} 超时 ({tool_step.timeout}s)"
            except Exception as e:
                last_error = str(e)

        if tool_step.on_failure == "abort":
            raise RuntimeError(last_error or f"步骤 {tool_step.id} 失败")

    async def _execute_condition(self, cond_step: ConditionStep, ctx: WorkflowContext):
        if cond_step.condition and cond_step.condition.evaluate(ctx):
            await self._execute_steps(cond_step.then_steps, ctx)
        else:
            await self._execute_steps(cond_step.else_steps, ctx)

    async def _execute_parallel(self, para_step: ParallelStep, ctx: WorkflowContext):
        tasks = []
        branch_contexts = []
        for branch in para_step.branches:
            branch_ctx = ctx.clone()
            branch_contexts.append(branch_ctx)
            tasks.append(self._execute_steps(branch, branch_ctx))
        results = await asyncio.gather(*tasks, return_exceptions=True)
        merged_results = {}
        for i, (result, bctx) in enumerate(zip(results, branch_contexts)):
            if isinstance(result, Exception):
                raise result
            merged_results[f"branch_{i}"] = dict(bctx.step_results)
            ctx.data.update(bctx.data)
        ctx.record_step(
            para_step.id,
            {
                "branches_completed": len(tasks),
                "branch_results": merged_results,
            },
        )

    async def _execute_foreach(self, foreach: ForEachStep, ctx: WorkflowContext):
        items = ctx.get(foreach.items_from, [])
        if not isinstance(items, list):
            items = [items]

        sem = asyncio.Semaphore(foreach.max_concurrency)

        async def process_item(item: Any, index: int):
            async with sem:
                item_ctx = ctx.clone()
                item_ctx.set("item", item)
                item_ctx.set("index", index)
                await self._execute_steps(foreach.steps, item_ctx)
                return item_ctx

        tasks = [process_item(item, i) for i, item in enumerate(items)]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        item_results = []
        for i, result in enumerate(results):
            if isinstance(result, WorkflowContext):
                item_results.append(dict(result.step_results))
                ctx.data[f"item_{i}"] = dict(result.data)
            elif isinstance(result, Exception):
                item_results.append({"error": str(result)})
        ctx.record_step(
            foreach.id,
            {
                "items_processed": len(results),
                "item_results": item_results,
            },
        )

    def _resolve_params(self, params: dict, ctx: WorkflowContext) -> dict:
        return {key: self._resolve_value(value, ctx) for key, value in params.items()}

    def _resolve_value(self, value: Any, ctx: WorkflowContext) -> Any:
        if isinstance(value, str) and value.startswith("$"):
            return ctx.get(value[1:], value)
        if isinstance(value, dict):
            return self._resolve_params(value, ctx)
        if isinstance(value, list):
            return [self._resolve_value(item, ctx) for item in value]
        return value

    def _apply_inputs(self, inputs: dict, ctx: WorkflowContext):
        for key, value in inputs.items():
            ctx.set(key, value)


class WorkflowToolBridge:
    """将 WorkflowEngine 包装为 Agent 可调用的工具"""

    def __init__(self, engine: WorkflowEngine, workflow_registry: dict[str, WorkflowDefinition]):
        self.engine = engine
        self.workflows = workflow_registry

    async def run_workflow(self, name: str, context: dict | None = None) -> dict:
        wf = self.workflows.get(name)
        if not wf:
            return {"success": False, "error": f"未找到工作流: {name}"}
        try:
            result_ctx = await self.engine.execute(wf, context)
            return {"success": True, "data": result_ctx.data, "steps": result_ctx.step_results}
        except Exception as e:
            return {"success": False, "error": str(e)}

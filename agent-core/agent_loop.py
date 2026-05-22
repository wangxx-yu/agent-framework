from __future__ import annotations

## 文件职责：Agent 核心运行时：工具调用执行、LLM 交互、中断恢复、熔断保护的主循环编排

import json
import time
import uuid
from copy import deepcopy
from dataclasses import dataclass
from typing import AsyncGenerator

from context_enricher import ContextEnricher
from core.context import SessionContext
from core.llm import LLMClient
from core.protocols import ToolExecutionPolicy
from interrupts.interrupt import InterruptHandler, InterruptType
from human_in_the_loop import EscalationPolicy, HumanInTheLoop
from memory.context_compressor import ContextCompressor
from memory.learning_loop import LearningLoop
from monitoring import Monitor
from multi_agent.orchestrator import MultiAgentOrchestrator
from observability.metrics import MetricsCollector, get_collector
from observability.tracer import Tracer, _default_tracer, trace
from permissions.engine import Decision, PermissionEngine
from permissions.strategies.base import PermissionStrategy
from planning.planner import Planner
from planning.reasoning_sandwich import ReasoningSandwich
from planning.spec_lock import SpecLock
from recovery.error_classifier import ErrorClassifier
from recovery.fallback import FallbackAction, FallbackResult, FallbackStrategy
from recovery.retry import RetryConfig, RetryPolicy
from safety.circuit_breaker import CircuitBreaker
from safety.input_sanitizer import InputSanitizer, NoOpInputSanitizer
from safety.output_sanitizer import NoOpSanitizer, OutputSanitizer
from storage.interface import MessageStore
from token_budget import TokenBudget
from tools.registry import ToolRegistry
from validation.result_validator import ResultValidator
from workflow.engine import WorkflowToolBridge
from skills.manifest import SkillOrchestrator


@dataclass
class QueryConfig:
    cwd: str
    system_prompt: str = "You are a coding assistant. Use the available tools to complete the task."
    max_turns: int = 100
    token_budget: int = 200000
    enable_workflow: bool = False
    tool_retry_config: RetryConfig | None = None
    enable_result_validation: bool = True
    tenant_id: str = ""


class AgentLoop:
    def __init__(
        self,
        config: QueryConfig,
        llm: LLMClient,
        tools: ToolRegistry,
        permissions: PermissionEngine,
        ctx: SessionContext,
        *,
        interrupt_handler: InterruptHandler | None = None,
        message_store: MessageStore | None = None,
        context_enricher: ContextEnricher | None = None,
        workflow_bridge: WorkflowToolBridge | None = None,
        circuit_breaker: CircuitBreaker | None = None,
        monitor: Monitor | None = None,
        metrics_collector: MetricsCollector | None = None,
        tracer: Tracer | None = None,
        permission_strategy: PermissionStrategy | None = None,
        execution_policy: ToolExecutionPolicy | None = None,
        context_compressor: ContextCompressor | None = None,
        planner: Planner | None = None,
        orchestrator: MultiAgentOrchestrator | None = None,
        skill_orchestrator: SkillOrchestrator | None = None,
        learning_loop: LearningLoop | None = None,
        output_sanitizer: OutputSanitizer | None = None,
        reasoning_sandwich: ReasoningSandwich | None = None,
        spec_lock: SpecLock | None = None,
        input_sanitizer: InputSanitizer | None = None,
        human_in_the_loop: HumanInTheLoop | None = None,
    ):
        self.config = config
        self.llm = llm
        self.tools = tools
        self.permissions = permissions
        self.ctx = ctx
        self.interrupts = interrupt_handler or InterruptHandler()
        self.message_store = message_store
        self.context_enricher = context_enricher
        self.workflow_bridge = workflow_bridge
        self.circuit_breaker = circuit_breaker or CircuitBreaker()
        self.monitor = monitor or Monitor()
        self._metrics_collector = metrics_collector or get_collector()
        self._tracer = tracer or _default_tracer
        self._permission_strategy = permission_strategy
        self._execution_policy = execution_policy  # injected, or FallbackStrategy used inline
        self._compressor = context_compressor
        self._planner = planner
        self._orchestrator = orchestrator
        self._skill_orchestrator = skill_orchestrator
        self._learning_loop = learning_loop
        self._output_sanitizer = output_sanitizer or NoOpSanitizer()
        self._reasoning_sandwich = reasoning_sandwich
        self._spec_lock = spec_lock
        self._input_sanitizer = input_sanitizer or NoOpInputSanitizer()
        self._hitl = human_in_the_loop
        if getattr(self.circuit_breaker, "on_trip", None) is None:
            self.circuit_breaker.on_trip = self._record_circuit_breaker_trip
        if self.config.tenant_id:
            self.token_budget = TokenBudget.get_tenant(self.config.tenant_id, budget=config.token_budget)
        else:
            self.token_budget = TokenBudget(budget=config.token_budget)
        self._retry_policy = RetryPolicy(config.tool_retry_config or RetryConfig(max_retries=2))
        self._validator = ResultValidator()
        self._aborted = False
        self.messages: list[dict] = []
        self._pending_interrupt_tool_calls: dict[str, dict] = {}
        self._consecutive_tool_turns = 0

    def _sanitize(self, text: str) -> str:
        """对输出文本应用安全过滤"""
        return self._output_sanitizer.sanitize(text)

    @trace("agent_loop.run")
    async def run(self, prompt: str) -> AsyncGenerator[dict, None]:
        task_id = str(uuid.uuid4())[:8]
        request_id = str(uuid.uuid4())
        self._tracer.set_request_id(request_id)
        self._consecutive_tool_turns = 0
        start_time = time.time()
        turn_count = 0
        success = False
        prompt_text = prompt.strip()
        aborted = False
        appended_user_message = False

        try:
            if self._pending_interrupt_tool_calls:
                # Resume mode: ignore any "continue" style prompt and consume the stored decision.
                pass
            elif not prompt_text:
                yield {"type": "error", "message": self._sanitize("Prompt is required to start a new run")}
                await self._record_run_metrics(task_id, success, turn_count, start_time, request_id)
                return
            else:
                safe_prompt, warnings = self._input_sanitizer.sanitize(prompt)
                self.messages.append({"role": "user", "content": safe_prompt})
                appended_user_message = True
                if warnings:
                    self.messages.insert(0, {"role": "system", "content": " | ".join(warnings)})

            if self._orchestrator is not None:
                complexity = await self._assess_complexity(prompt)
                if complexity == "complex":
                    result = await self._orchestrator.run(task_description=prompt)
                    if result.success:
                        success = True
                        final_content = result.final_answer or str(result.agent_outputs)
                        yield {"type": "done", "content": self._sanitize(final_content)}
                        await self._record_run_metrics(task_id, success, turn_count, start_time, request_id)
                        return

            system_prompt = await self._build_system_prompt()

            if self._planner:
                plan = await self._planner.create_plan(goal=prompt, context="")
                plan_text = plan.format_for_prompt()
                system_prompt = system_prompt + "\n\n" + plan_text

            if self._skill_orchestrator:
                skill_names = await self._skill_orchestrator.select_by_llm(task=prompt, context="")
                if skill_names:
                    skill_outputs = self._skill_orchestrator.execute_chain(skill_names, {"task": prompt})
                    skill_hint = f"\n[可用技能结果] {skill_outputs}"
                    system_prompt = system_prompt + "\n" + skill_hint

            while turn_count < self.config.max_turns:
                if self._aborted:
                    self._aborted = False
                    aborted = True
                    yield {"type": "aborted"}
                    break

                if self.token_budget.is_exhausted or (
                    self._compressor is None and self.token_budget.should_compact()
                ):
                    response = await self._force_final_answer(system_prompt, reason="token_budget")
                    if usage := response.get("usage"):
                        self.ctx.add_usage(usage["prompt_tokens"], usage["completion_tokens"])
                    msg = response["choices"][0]["message"]
                    self.messages.append(msg)
                    if self.message_store:
                        await self.message_store.save(self.ctx.session_id, self.messages)
                    success = True
                    yield {"type": "done", "content": self._sanitize(msg.get("content", ""))}
                    break

                resumed_pairs, unresolved_interrupts = await self._drain_pending_interrupts()
                if resumed_pairs:
                    for _, result in resumed_pairs:
                        if result.interrupt:
                            yield {"type": "interrupt", "interrupt": result.interrupt}
                    yield {"type": "tool_results", "results": [result for _, result in resumed_pairs]}

                if unresolved_interrupts:
                    for interrupt in unresolved_interrupts:
                        yield {"type": "interrupt", "interrupt": interrupt}
                    break

                if resumed_pairs:
                    continue

                # HITL 超时升级检查
                if self._hitl is not None:
                    escalated = await self._check_hitl_timeouts(self._pending_interrupt_tool_calls)
                    if escalated:
                        for item in escalated:
                            yield {"type": "hitl_escalation", "interrupt_id": item["interrupt_id"], "action": item["action"]}
                        continue

                turn_count += 1

                if turn_count == 1 and self._reasoning_sandwich is not None:
                    tool_names = [t.name for t in self.tools.get_all()]
                    try:
                        analysis = await self._reasoning_sandwich.reason(
                            goal=prompt, context=system_prompt, tools=tool_names,
                        )
                        self.messages.insert(
                            0,
                            {"role": "system", "content": f"[推理分析] {json.dumps(analysis, ensure_ascii=False)}"},
                        )
                    except Exception:
                        pass  # 推理分析失败不阻塞主流程

                if self._compressor and self._compressor.should_compact(self.token_budget):
                    self.messages = await self._compressor.compact(self.messages, self.token_budget)

                # 连续工具调用护栏：5 轮提醒，10 轮强制停止
                if self._consecutive_tool_turns >= 10:
                    response = await self._force_final_answer(system_prompt, reason="tool_loop")
                    if usage := response.get("usage"):
                        self.token_budget.consume(usage["total_tokens"])
                        self.ctx.add_usage(usage["prompt_tokens"], usage["completion_tokens"])
                    msg = response["choices"][0]["message"]
                    self.messages.append(msg)
                    if self.message_store:
                        await self.message_store.save(self.ctx.session_id, self.messages)
                    success = True
                    self._consecutive_tool_turns = 0
                    yield {"type": "done", "content": self._sanitize(msg.get("content", ""))}
                    break
                elif self._consecutive_tool_turns >= 5:
                    system_prompt += (
                        "\n\n[系统提示] 你已经连续调用了多次工具。"
                        "如果已获取足够信息，请立刻给出最终回答，不要再调用工具。"
                    )
                    tool_choice = "auto"
                else:
                    tool_choice = "auto"

                llm_start = time.perf_counter()
                response = await self.llm.chat(
                    messages=self.messages,
                    system_prompt=system_prompt,
                    tools=self._build_tool_definitions(),
                    tool_choice=tool_choice,
                )
                llm_latency_ms = (time.perf_counter() - llm_start) * 1000

                choice = response["choices"][0]
                msg = choice["message"]
                finish_reason = choice["finish_reason"]

                if usage := response.get("usage"):
                    self.token_budget.consume(usage["total_tokens"])
                    self.ctx.add_usage(usage["prompt_tokens"], usage["completion_tokens"])
                    await self._metrics_collector.record_llm_call(llm_latency_ms, usage["total_tokens"])

                self.messages.append(msg)

                if self.message_store:
                    await self.message_store.save(self.ctx.session_id, self.messages)

                if finish_reason != "tool_calls" or not msg.get("tool_calls"):
                    success = True
                    self._consecutive_tool_turns = 0
                    yield {"type": "done", "content": self._sanitize(msg.get("content", ""))}
                    break

                tool_calls = msg["tool_calls"]
                self._consecutive_tool_turns += 1
                approved, denied_results, interrupts = await self._check_permissions(tool_calls)

                for interrupt in interrupts:
                    yield {"type": "interrupt", "interrupt": interrupt}

                resumed_tool_calls, resumed_denials, unresolved_interrupts = (
                    self._consume_pending_interrupt_resolutions()
                )
                result_pairs, clarification_interrupts = await self._execute_tool_batch(
                    tool_calls=tool_calls,
                    approved_tool_calls=approved + resumed_tool_calls,
                    denied_results=denied_results + resumed_denials,
                )

                if result_pairs:
                    for _, result in result_pairs:
                        if result.interrupt:
                            yield {"type": "interrupt", "interrupt": result.interrupt}
                    yield {"type": "tool_results", "results": [result for _, result in result_pairs]}

                for interrupt in clarification_interrupts:
                    yield {"type": "interrupt", "interrupt": interrupt}

                resumed_pairs, unresolved_interrupts = await self._drain_pending_interrupts()
                if resumed_pairs:
                    # Resolution was provided between yields — execute and continue
                    yield {"type": "tool_results", "results": [result for _, result in resumed_pairs]}
                    continue

                if unresolved_interrupts:
                    # No resolution yet — stop and wait for human input; don't
                    # re-yield the same interrupts that were already yielded above.
                    break

            else:
                yield {"type": "error", "message": self._sanitize(f"Max turns reached ({self.config.max_turns})")}

            if success and self._learning_loop:
                final_output = self.messages[-1].get("content", "") if self.messages else ""
                await self._learning_loop.reflect(
                    task=prompt, result={"output": final_output}, success=True, llm=self.llm,
                )

            await self._record_run_metrics(task_id, success and not aborted, turn_count, start_time, request_id)
        finally:
            if appended_user_message and not success and self.messages:
                last_message = self.messages[-1]
                if last_message.get("role") == "user" and last_message.get("content") == prompt:
                    self.messages.pop()
            if self._aborted and not aborted:
                self._aborted = False

    async def _check_permissions(
        self, tool_calls: list[dict]
    ) -> tuple[list[dict], list[tuple[dict, FallbackResult]], list[dict]]:
        approved: list[dict] = []
        denied: list[tuple[dict, FallbackResult]] = []
        interrupts: list[dict] = []

        for tc in tool_calls:
            tool_name = tc["function"]["name"]
            try:
                tool_args = json.loads(tc["function"]["arguments"])
            except (json.JSONDecodeError, TypeError, KeyError) as e:
                denied.append((tc, self._make_denied_result(tool_name, f"Invalid tool call arguments: {e}")))
                continue
            decision = self.permissions.check(tool_name)

            if decision == Decision.DENY:
                denied.append((tc, self._make_denied_result(tool_name, "Tool execution denied by policy")))
                continue

            if decision == Decision.ASK:
                # HITL 检查：AUTO 模式则自动批准
                if self._hitl is not None:
                    should_int, _mode, _timeout = self._hitl.should_interrupt(tool_name, tool_args)
                    if not should_int:
                        approved.append(tc)
                        continue

                if self._permission_strategy is not None:
                    resolved = await self._permission_strategy.resolve_ask(tool_name, tool_args)
                    if resolved:
                        approved.append(tc)
                    else:
                        denied.append((tc, self._make_denied_result(tool_name, "Tool execution denied by strategy")))
                    continue
                interrupt = self.interrupts.create(
                    InterruptType.PERMISSION_ASK,
                    tool_name=tool_name,
                    args=tool_args,
                    message=f"Allow tool execution: {tool_name}?",
                    session_id=self.ctx.session_id,
                )
                if self._hitl is not None:
                    self._hitl.record_interrupt_created(interrupt.interrupt_id)
                interrupt_dict = interrupt.to_dict()
                interrupts.append(interrupt_dict)
                self._pending_interrupt_tool_calls[interrupt.interrupt_id] = {
                    "mode": "approval",
                    "tool_call": tc,
                    "interrupt": interrupt_dict,
                }
                continue

            tool = self.tools.get(tool_name)
            if tool and tool.requires_approval:
                # HITL 检查：AUTO 模式则跳过审批
                if self._hitl is not None:
                    should_int, _mode, _timeout = self._hitl.should_interrupt(tool_name, tool_args)
                    if not should_int:
                        approved.append(tc)
                        continue

                if self._permission_strategy is not None:
                    resolved = await self._permission_strategy.resolve_ask(tool_name, tool_args)
                    if not resolved:
                        denied.append((tc, self._make_denied_result(tool_name, "Tool approval denied by strategy")))
                        continue
                else:
                    interrupt = self.interrupts.create(
                        InterruptType.TOOL_APPROVAL,
                        tool_name=tool_name,
                        args=tool_args,
                        message=f"Tool requires approval: {tool_name}",
                        session_id=self.ctx.session_id,
                    )
                    if self._hitl is not None:
                        self._hitl.record_interrupt_created(interrupt.interrupt_id)
                    interrupt_dict = interrupt.to_dict()
                    interrupts.append(interrupt_dict)
                    self._pending_interrupt_tool_calls[interrupt.interrupt_id] = {
                        "mode": "approval",
                        "tool_call": tc,
                        "interrupt": interrupt_dict,
                    }
                    continue

            approved.append(tc)

        # ── Param-level validation ───────────────────────
        for tc in list(approved):
            tool_name = tc["function"]["name"]
            try:
                tool_args = json.loads(tc["function"]["arguments"])
            except (json.JSONDecodeError, TypeError, KeyError):
                approved.remove(tc)
                denied.append((tc, self._make_denied_result(
                    tool_name, "Invalid arguments for param validation",
                )))
                continue

            # 路径遍历防护
            if tool_name in ("file_read", "file_edit", "file_write"):
                for key in ("path", "file_path", "filename"):
                    if key in tool_args:
                        ok, msg = PermissionEngine.validate_file_path(tool_args[key], self.config.cwd)
                        if not ok:
                            approved.remove(tc)
                            denied.append((tc, self._make_denied_result(tool_name, msg)))
                            break

            # 危险命令防护
            if tool_name == "bash":
                cmd = tool_args.get("command", "")
                ok, msg = PermissionEngine.validate_bash_command(cmd)
                if not ok:
                    approved.remove(tc)
                    denied.append((tc, self._make_denied_result(tool_name, msg)))
                    continue

            # 参数级规则匹配
            for key, value in tool_args.items():
                if not isinstance(value, str):
                    continue
                decision = self.permissions.check_param(tool_name, key, value)
                if decision == Decision.DENY:
                    approved.remove(tc)
                    denied.append((tc, self._make_denied_result(
                        tool_name, f"Param rule denied: {key}={value[:80]}",
                    )))
                    break

        return approved, denied, interrupts

    async def _execute_with_recovery(self, tool_calls: list[dict]) -> list[FallbackResult]:
        results: list[FallbackResult] = []

        for tc in tool_calls:
            tool_name = tc["function"]["name"]
            tool_args = json.loads(tc["function"]["arguments"])

            async def _call_tool() -> object:
                if tool_name == "run_workflow":
                    if not self.workflow_bridge:
                        raise ValueError("Workflow support is not enabled")
                    return await self.workflow_bridge.run_workflow(
                        tool_args["name"], tool_args.get("context", {})
                    )

                tool = self.tools.get(tool_name)
                if not tool:
                    raise ValueError(f"Unknown tool: {tool_name}")

                tool_result = await tool.call(tool_args)
                if not tool_result.success:
                    raise RuntimeError(tool_result.error or f"{tool_name} failed")
                return tool_result.data

            async def _protected_call() -> object:
                return await self.circuit_breaker.execute(tool_name, _call_tool)

            async def _human_callback(name: str, error: str) -> dict | None:
                interrupt = self.interrupts.create(
                    InterruptType.CLARIFICATION,
                    tool_name=name,
                    args=tool_args,
                    message=f"Tool {name} failed ({error}). Provide guidance or skip.",
                    session_id=self.ctx.session_id,
                )
                return interrupt.to_dict()

            if self._execution_policy is not None:
                try:
                    results.append(await self._execution_policy.execute(_protected_call, tool_name, _human_callback))
                except Exception as exc:
                    results.append(
                        FallbackResult(
                            tool_name=tool_name,
                            success=False,
                            error=str(exc),
                            attempts=[{"error": str(exc), "category": ErrorClassifier.classify(exc).value}],
                        )
                    )
            else:
                fallback = FallbackStrategy(
                    max_retries=self._retry_policy.config.max_retries,
                    allow_skip=True,
                    ask_human=True,
                )
                try:
                    results.append(await fallback.execute(_protected_call, tool_name, _human_callback))
                except Exception as exc:
                    results.append(
                        FallbackResult(
                            tool_name=tool_name,
                            success=False,
                            error=str(exc),
                            attempts=[{"error": str(exc), "category": ErrorClassifier.classify(exc).value}],
                        )
                    )

        return results

    def _validate_results(self, tool_calls: list[dict], results: list[FallbackResult]) -> list[FallbackResult]:
        for tc, result in zip(tool_calls, results):
            if not result.success or result.data is None:
                continue

            tool_name = tc["function"]["name"]
            if tool_name == "run_workflow":
                continue

            tool = self.tools.get(tool_name)
            schema = getattr(tool, "output_schema", None) if tool else None
            if schema is None:
                continue

            data = result.data.__dict__ if hasattr(result.data, "__dict__") else result.data
            if not isinstance(data, dict):
                continue

            validation = self._validator.validate(data, schema)
            if not validation.valid:
                result.success = False
                result.error = f"Result validation failed: {'; '.join(validation.errors)}"
            else:
                result.data = validation.validated_data

        return results

    async def _build_system_prompt(self) -> str:
        prompt = self.config.system_prompt
        if self.context_enricher:
            prompt = await self.context_enricher.build_system_prompt(prompt)
        if self._spec_lock:
            prompt = self._spec_lock.inject(prompt)
        return prompt

    async def _force_final_answer(self, system_prompt: str, *, reason: str) -> dict:
        if reason == "token_budget":
            final_instruction = (
                "Token 预算已经用尽或接近用尽。现在禁止再调用任何工具，"
                "请只根据上面的已有信息给出尽可能有用的阶段性总结；"
                "如果信息不足，请明确说明需要分批阅读或缩小范围。"
            )
        else:
            final_instruction = (
                "你已经连续调用了太多次工具。现在禁止再调用任何工具，"
                "请只根据上面的工具结果，用自然语言给出最终回答。"
            )
        messages = [
            *self.messages,
            {
                "role": "user",
                "content": final_instruction,
            },
        ]
        try:
            return await self.llm.chat(
                messages=messages,
                system_prompt=system_prompt,
                tools=None,
                tool_choice="none",
            )
        except TypeError:
            return await self.llm.chat(
                messages=messages,
                system_prompt=system_prompt,
                tools=None,
            )

    async def _assess_complexity(self, prompt: str) -> str:
        """用轻量 LLM 调用判断任务是简单查询还是复杂任务。"""
        assessment_prompt = (
            "判断以下用户请求的复杂度。如果只需要简单知识问答或单一操作，回复 'simple'；"
            "如果需要多步骤规划、多工具协作或复杂推理，回复 'complex'。只回复一个单词。\n\n"
            f"用户请求: {prompt}"
        )
        try:
            response = await self.llm.chat(
                messages=[{"role": "user", "content": assessment_prompt}],
                system_prompt="你是一个任务复杂度评估器。只回复 'simple' 或 'complex'。",
                temperature=0.0,
                max_tokens=10,
            )
            content = response["choices"][0]["message"].get("content", "").strip().lower()
            return "complex" if "complex" in content else "simple"
        except Exception:
            # 评估失败默认走正常循环，不阻塞任务
            return "simple"

    def _build_tool_definitions(self) -> list[dict]:
        tool_defs = [tool.to_openai_schema() for tool in self.tools.get_all()]
        if self.workflow_bridge:
            tool_defs.append(
                {
                    "type": "function",
                    "function": {
                        "name": "run_workflow",
                        "description": "Run a registered workflow by name.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string", "description": "Workflow name"},
                                "context": {"type": "object", "description": "Workflow input context"},
                            },
                            "required": ["name"],
                        },
                    },
                }
            )
        return tool_defs

    def _result_to_message_content(self, result: FallbackResult) -> str:
        payload = {
            "tool_name": result.tool_name,
            "success": result.success,
            "data": result.data,
            "error": result.error,
            "action_taken": result.action_taken.value,
        }
        if result.interrupt:
            payload["interrupt"] = result.interrupt
        return json.dumps(payload, ensure_ascii=False, default=str)

    def abort(self):
        self._aborted = True

    def resume_with_decision(self, interrupt_id: str, decision: bool, data: dict | None = None) -> dict:
        return self.interrupts.resume_with_decision(interrupt_id, decision, data)

    async def _drain_pending_interrupts(
        self,
    ) -> tuple[list[tuple[dict, FallbackResult]], list[dict]]:
        if not self._pending_interrupt_tool_calls:
            return [], []

        ordered_tool_calls = [entry["tool_call"] for entry in self._pending_interrupt_tool_calls.values()]
        approved, denied, unresolved = self._consume_pending_interrupt_resolutions()
        result_pairs, clarification_interrupts = await self._execute_tool_batch(
            tool_calls=ordered_tool_calls,
            approved_tool_calls=approved,
            denied_results=denied,
        )
        unresolved_interrupts = [*clarification_interrupts, *unresolved]
        return result_pairs, unresolved_interrupts

    def _consume_pending_interrupt_resolutions(
        self,
    ) -> tuple[list[dict], list[tuple[dict, FallbackResult]], list[dict]]:
        approved: list[dict] = []
        denied: list[tuple[dict, FallbackResult]] = []
        unresolved: list[dict] = []

        for interrupt_id, entry in list(self._pending_interrupt_tool_calls.items()):
            resolution = self.interrupts.consume_resolution(interrupt_id)
            if resolution is None:
                unresolved.append(entry["interrupt"])
                continue

            self._pending_interrupt_tool_calls.pop(interrupt_id, None)
            tool_call = entry["tool_call"]
            tool_name = tool_call["function"]["name"]
            mode = entry.get("mode", "approval")

            if mode == "clarification":
                if resolution["decision"]:
                    approved.append(self._build_resumed_tool_call(tool_call, resolution.get("data")))
                else:
                    denied.append(
                        (
                            tool_call,
                            self._make_denied_result(
                                tool_name,
                                "Tool execution skipped after user clarification",
                            ),
                        )
                    )
                continue

            if resolution["decision"]:
                approved.append(tool_call)
            else:
                denied.append((tool_call, self._make_denied_result(tool_name, "Tool execution denied by user")))

        return approved, denied, unresolved

    async def _execute_tool_batch(
        self,
        tool_calls: list[dict],
        approved_tool_calls: list[dict],
        denied_results: list[tuple[dict, FallbackResult]],
    ) -> tuple[list[tuple[dict, FallbackResult]], list[dict]]:
        result_by_tool_call_id: dict[str, FallbackResult] = {}
        clarification_interrupts: list[dict] = []

        if approved_tool_calls:
            exec_results = await self._execute_with_recovery(approved_tool_calls)
            for result in exec_results:
                if result.data is not None:
                    try:
                        result.data = self.permissions.sanitize_output(result.tool_name, result.data)
                    except Exception:
                        pass
            if self.config.enable_result_validation:
                exec_results = self._validate_results(approved_tool_calls, exec_results)
            for tc, result in zip(approved_tool_calls, exec_results):
                if result.interrupt and result.interrupt.get("type") == InterruptType.CLARIFICATION.value:
                    self._pending_interrupt_tool_calls[result.interrupt["interrupt_id"]] = {
                        "mode": "clarification",
                        "tool_call": tc,
                        "interrupt": result.interrupt,
                    }
                    clarification_interrupts.append(result.interrupt)
                    continue
                result_by_tool_call_id[tc["id"]] = result

        for tc, result in denied_results:
            result_by_tool_call_id[tc["id"]] = result

        ordered_pairs: list[tuple[dict, FallbackResult]] = []
        for tc in tool_calls:
            result = result_by_tool_call_id.get(tc["id"])
            if result is None:
                continue
            ordered_pairs.append((tc, result))

        if ordered_pairs:
            await self._append_tool_messages(ordered_pairs)

        return ordered_pairs, clarification_interrupts

    async def _append_tool_messages(self, result_pairs: list[tuple[dict, FallbackResult]]):
        for tc, result in result_pairs:
            self.messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": self._result_to_message_content(result),
                }
            )

        if self.message_store:
            await self.message_store.save(self.ctx.session_id, self.messages)

    @staticmethod
    def _make_denied_result(tool_name: str, error: str) -> FallbackResult:
        return FallbackResult(
            tool_name=tool_name,
            success=False,
            error=error,
            action_taken=FallbackAction.ABORT,
        )

    @staticmethod
    def _build_resumed_tool_call(tool_call: dict, resolution_data: dict | None) -> dict:
        resumed_tool_call = deepcopy(tool_call)
        data = resolution_data or {}
        current_args = json.loads(resumed_tool_call["function"]["arguments"])
        replacement_args = data.get("args") or data.get("tool_args")
        merged_args = data.get("merge_args") or data.get("patch_args")

        if isinstance(replacement_args, dict):
            next_args = replacement_args
        elif isinstance(merged_args, dict):
            next_args = {**current_args, **merged_args}
        else:
            next_args = current_args

        resumed_tool_call["function"]["arguments"] = json.dumps(next_args, ensure_ascii=False)
        return resumed_tool_call

    async def _check_hitl_timeouts(self, pending: dict[str, dict]) -> list[dict]:
        """检查待处理中断是否超时，按升级策略处理。返回已升级的中断列表。"""
        if self._hitl is None:
            return []
        upgraded: list[dict] = []
        for interrupt_id, entry in list(pending.items()):
            tool_name = entry.get("tool_call", {}).get("function", {}).get("name", "")
            escalation = self._hitl.check_timeout(interrupt_id, tool_name)
            if escalation is None:
                continue
            tc = entry["tool_call"]
            if escalation == EscalationPolicy.AUTO_APPROVE:
                pending.pop(interrupt_id)
                upgraded.append({"interrupt_id": interrupt_id, "action": "auto_approved", "tool_call": tc})
            elif escalation == EscalationPolicy.AUTO_DENY:
                pending.pop(interrupt_id)
                upgraded.append({"interrupt_id": interrupt_id, "action": "auto_denied", "tool_call": tc})
            elif escalation == EscalationPolicy.SKIP:
                pending.pop(interrupt_id)
                upgraded.append({"interrupt_id": interrupt_id, "action": "skipped", "tool_call": tc})
            elif escalation == EscalationPolicy.ESCALATE:
                interrupt = self.interrupts.create(
                    InterruptType.CONFIRMATION,
                    tool_name=tool_name,
                    message=f"[升级] {tool_name} 操作等待超时，需上级审批",
                    session_id=self.ctx.session_id,
                )
                self._hitl.record_interrupt_created(interrupt.interrupt_id)
                pending.pop(interrupt_id)
                upgraded.append({"interrupt_id": interrupt_id, "action": "escalated", "new_interrupt": interrupt.to_dict()})
        return upgraded

    async def _record_run_metrics(self, task_id: str, success: bool, turn_count: int, start_time: float, request_id: str = ""):
        elapsed_ms = (time.time() - start_time) * 1000
        await self._metrics_collector.record_task(task_id, success, turn_count, self.token_budget.used, elapsed_ms, request_id, tenant_id=self.config.tenant_id)
        self.monitor.record(task_id, success, turn_count, self.token_budget.used)

    def _record_circuit_breaker_trip(self, _tool_name: str):
        # 直接递增底层计数器（CPython GIL 保证 int += 1 原子性），
        # 避免 sync→async 桥接的调度时差问题。
        self._metrics_collector._circuit_breaker_trips += 1
        self.monitor.record_circuit_breaker_trip()

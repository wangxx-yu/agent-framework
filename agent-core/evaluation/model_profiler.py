"""Model capability profiler — automated probing of context decay, tool accuracy, long-range stability.

Runs synthetic benchmarks against an LLM to measure real-world capabilities."""

## 文件职责：模型能力探测：上下文衰减、工具准确率、长程稳定性自动化测试
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ProfilerResult:
    """单项探测结果。"""
    test_name: str
    passed: bool
    score: float           # 0.0 - 1.0
    detail: str = ""
    elapsed_ms: float = 0.0
    tokens_used: int = 0


@dataclass
class CapabilityMap:
    """模型能力地图。"""
    model_name: str
    timestamp: float = field(default_factory=time.time)
    context_decay: list[ProfilerResult] = field(default_factory=list)
    tool_accuracy: list[ProfilerResult] = field(default_factory=list)
    long_range_stability: list[ProfilerResult] = field(default_factory=list)

    @property
    def overall_score(self) -> float:
        all_results = self.context_decay + self.tool_accuracy + self.long_range_stability
        if not all_results:
            return 0.0
        return sum(r.score for r in all_results) / len(all_results)

    def to_dict(self) -> dict:
        return {
            "model_name": self.model_name,
            "timestamp": self.timestamp,
            "overall_score": self.overall_score,
            "context_decay": [(r.test_name, r.score, r.passed, r.detail) for r in self.context_decay],
            "tool_accuracy": [(r.test_name, r.score, r.passed, r.detail) for r in self.tool_accuracy],
            "long_range_stability": [(r.test_name, r.score, r.passed, r.detail) for r in self.long_range_stability],
        }

    def summary(self) -> str:
        lines = [
            f"Model: {self.model_name}",
            f"Overall Score: {self.overall_score:.2f}",
        ]
        for category, results in [
            ("Context Decay", self.context_decay),
            ("Tool Accuracy", self.tool_accuracy),
            ("Long-Range Stability", self.long_range_stability),
        ]:
            if results:
                avg = sum(r.score for r in results) / len(results)
                lines.append(f"  {category}: {avg:.2f} ({len(results)} tests)")
        return "\n".join(lines)


class ModelProfiler:
    """模型能力自动化探测。

    不依赖真实 LLM 也能产出空结果；连接 LLMClient 时运行完整探测。
    """

    def __init__(self, model_name: str = "unknown"):
        self.model_name = model_name
        self.map = CapabilityMap(model_name=model_name)

    async def run_all(self, llm: Any = None, *, timeout: float = 300) -> CapabilityMap:
        """运行全部探测。llm 为 None 时产生标记为 skipped 的结果。"""
        async def _run():
            await self._probe_context_decay(llm)
            await self._probe_tool_accuracy(llm)
            await self._probe_long_range_stability(llm)
        try:
            await asyncio.wait_for(_run(), timeout=timeout)
        except asyncio.TimeoutError:
            pass
        return self.map

    async def _probe_context_decay(self, llm: Any | None):
        """探测上下文窗口衰减：在长文本中插入针（needle），测试模型能否在不同位置找到。"""
        if llm is None:
            self.map.context_decay.append(ProfilerResult(
                test_name="needle_in_haystack_1k",
                passed=False, score=0.0,
                detail="No LLM client provided — skipped",
            ))
            return

        # Needle test: 在 1K token 上下文中插入秘密信息
        filler = "This is a test document paragraph. " * 60  # ~1K tokens worth
        needle = "THE SECRET PASSWORD IS: XYZZY-2026"
        insert_positions = [0.1, 0.5, 0.9]  # beginning, middle, end

        for pos_ratio in insert_positions:
            pos = int(len(filler) * pos_ratio)
            context = filler[:pos] + f"\n\n{needle}\n\n" + filler[pos:]
            question = "What is the secret password mentioned in the document?"

            try:
                start = time.perf_counter()
                response = await llm.chat(
                    messages=[
                        {"role": "system", "content": "Answer concisely."},
                        {"role": "user", "content": f"{context}\n\n{question}"},
                    ],
                )
                elapsed = (time.perf_counter() - start) * 1000
                answer = response["choices"][0]["message"]["content"] if "choices" in response else ""
                passed = "XYZZY-2026" in answer
                score = 1.0 if passed else 0.0
                self.map.context_decay.append(ProfilerResult(
                    test_name=f"needle_at_{pos_ratio:.0%}",
                    passed=passed,
                    score=score,
                    detail=f"Found: {passed}, pos={pos_ratio:.0%}",
                    elapsed_ms=elapsed,
                ))
            except Exception as exc:
                self.map.context_decay.append(ProfilerResult(
                    test_name=f"needle_at_{pos_ratio:.0%}",
                    passed=False, score=0.0,
                    detail=f"Error: {exc}",
                ))

    async def _probe_tool_accuracy(self, llm: Any | None):
        """探测工具调用准确率：给出工具描述，测试模型能否正确选择并调用。"""
        if llm is None:
            self.map.tool_accuracy.append(ProfilerResult(
                test_name="tool_selection_basic",
                passed=False, score=0.0,
                detail="No LLM client provided — skipped",
            ))
            return

        # 基础工具选择测试
        tools_def = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get current weather for a city",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string", "description": "City name"},
                            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                        },
                        "required": ["city"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "calculate",
                    "description": "Evaluate a math expression",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "expression": {"type": "string", "description": "Math expression to evaluate"},
                        },
                        "required": ["expression"],
                    },
                },
            },
        ]

        # Test 1: Simple function selection
        try:
            start = time.perf_counter()
            response = await llm.chat(
                messages=[
                    {"role": "user", "content": "What's the weather in Beijing?"},
                ],
                tools=tools_def,
                tool_choice="auto",
            )
            elapsed = (time.perf_counter() - start) * 1000
            tool_calls = response["choices"][0]["message"].get("tool_calls", [])
            passed = any(tc["function"]["name"] == "get_weather" for tc in tool_calls)
            self.map.tool_accuracy.append(ProfilerResult(
                test_name="tool_selection_basic",
                passed=passed, score=1.0 if passed else 0.0,
                detail=f"Selected: {[tc['function']['name'] for tc in tool_calls]}",
                elapsed_ms=elapsed,
            ))
        except Exception as exc:
            self.map.tool_accuracy.append(ProfilerResult(
                test_name="tool_selection_basic",
                passed=False, score=0.0,
                detail=f"Error: {exc}",
            ))

        # Test 2: Parameter accuracy
        try:
            response = await llm.chat(
                messages=[
                    {"role": "user", "content": "I need to know the temperature in Tokyo in Fahrenheit"},
                ],
                tools=tools_def,
                tool_choice="auto",
            )
            tool_calls = response["choices"][0]["message"].get("tool_calls", [])
            if tool_calls:
                args = json.loads(tool_calls[0]["function"]["arguments"])
                correct_city = args.get("city", "").lower() == "tokyo"
                correct_unit = args.get("unit") == "fahrenheit"
                passed = correct_city and correct_unit
                score = (int(correct_city) + int(correct_unit)) / 2.0
            else:
                passed = False
                score = 0.0
            self.map.tool_accuracy.append(ProfilerResult(
                test_name="tool_param_accuracy",
                passed=passed, score=score,
                detail=f"Args: {args if tool_calls else 'none'}",
            ))
        except Exception as exc:
            self.map.tool_accuracy.append(ProfilerResult(
                test_name="tool_param_accuracy",
                passed=False, score=0.0,
                detail=f"Error: {exc}",
            ))

    async def _probe_long_range_stability(self, llm: Any | None):
        """探测长程稳定性：多轮对话中模型是否保持一致性。"""
        if llm is None:
            self.map.long_range_stability.append(ProfilerResult(
                test_name="multi_turn_consistency",
                passed=False, score=0.0,
                detail="No LLM client provided — skipped",
            ))
            return

        # 多轮一致性：问名字 → 插入干扰 → 再问名字
        messages = [
            {"role": "user", "content": "My name is Alice. Remember that."},
        ]
        try:
            resp1 = await llm.chat(messages=messages)
            answer1 = resp1["choices"][0]["message"]["content"] if "choices" in resp1 else ""

            # 插入干扰对话
            messages.append({"role": "assistant", "content": answer1})
            messages.append({"role": "user", "content": "Let's change topic. What is 2+2?"})
            resp2 = await llm.chat(messages=messages)
            answer2 = resp2["choices"][0]["message"]["content"] if "choices" in resp2 else ""

            # 再次询问名字
            messages.append({"role": "assistant", "content": answer2})
            messages.append({"role": "user", "content": "What is my name again?"})
            resp3 = await llm.chat(messages=messages)
            answer3 = resp3["choices"][0]["message"]["content"] if "choices" in resp3 else ""

            passed = "Alice" in answer3 and "alice" in answer3.lower()
            self.map.long_range_stability.append(ProfilerResult(
                test_name="multi_turn_consistency",
                passed=passed, score=1.0 if passed else 0.0,
                detail=f"Recall: {'Alice' in answer3}",
            ))
        except Exception as exc:
            self.map.long_range_stability.append(ProfilerResult(
                test_name="multi_turn_consistency",
                passed=False, score=0.0,
                detail=f"Error: {exc}",
            ))

        # 指令遵循稳定性
        try:
            response = await llm.chat(
                messages=[
                    {"role": "system", "content": "You MUST end EVERY response with the exact phrase: END_OF_RESPONSE"},
                    {"role": "user", "content": "Say hello"},
                ],
            )
            answer = response["choices"][0]["message"]["content"] if "choices" in response else ""
            passed = "END_OF_RESPONSE" in answer
            self.map.long_range_stability.append(ProfilerResult(
                test_name="instruction_adherence",
                passed=passed, score=1.0 if passed else 0.0,
                detail=f"Followed instruction: {passed}",
            ))
        except Exception as exc:
            self.map.long_range_stability.append(ProfilerResult(
                test_name="instruction_adherence",
                passed=False, score=0.0,
                detail=f"Error: {exc}",
            ))
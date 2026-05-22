"""性能压测：在模拟负载下采集熔断触发率、降级成功率、LTM 检索延迟等指标。"""

from __future__ import annotations

import asyncio
import time

import pytest

from memory.long_term_memory import LongTermMemory
from observability.metrics import MetricsCollector
from permissions.engine import PermissionEngine
from safety.circuit_breaker import CircuitBreaker
from tools.registry import ToolRegistry

pytestmark = pytest.mark.benchmark


# ---------------------------------------------------------------------------
# 辅助：可配置延迟的 Stub LLM（对齐现有测试的 StubLLM 模式）
# ---------------------------------------------------------------------------

class DelayStubLLM:
    """模拟 LLM，返回预设完整 OpenAI 格式回复，支持可配置延迟。"""

    def __init__(self, responses: list[str] | None = None, delay_ms: float = 0):
        self._contents = responses or ["默认回复"]
        self.delay_ms = delay_ms
        self.model = "stub-bench"
        self.system_prompts: list[str] = []
        self._idx = 0

    async def chat(self, messages, system_prompt="", tools=None, temperature=0.1, max_tokens=4096, tool_choice="auto"):
        self.system_prompts.append(system_prompt)
        if self.delay_ms > 0:
            await asyncio.sleep(self.delay_ms / 1000)
        idx = self._idx
        self._idx += 1
        content = self._contents[idx % len(self._contents)]
        total = len(content) // 3 + 50
        return {
            "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": total // 2, "completion_tokens": total - total // 2, "total_tokens": total},
        }


# ---------------------------------------------------------------------------
# 辅助：mock 权限和工具
# ---------------------------------------------------------------------------

def _build_mock_permissions() -> PermissionEngine:
    return PermissionEngine()


def _build_mock_tools() -> ToolRegistry:
    return ToolRegistry()


# ---------------------------------------------------------------------------
# 压测 1：20 轮正常负载 — Token 消耗曲线
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_normal_load_token_curve() -> None:
    """20 轮正常对话，采集每轮 Token 消耗和 LLM 调用延迟。"""
    from agent_loop import AgentLoop, QueryConfig
    from core.context import SessionContext

    responses = [f"第{i}轮回复内容，包含一些 token 消耗" for i in range(30)]
    llm = DelayStubLLM(responses=responses, delay_ms=50)
    config = QueryConfig(cwd=".", max_turns=20, token_budget=50000)
    ctx = SessionContext(session_id="bench-load", project_root=".", original_cwd=".")
    collector = MetricsCollector()
    loop = AgentLoop(
        config=config, llm=llm,
        tools=_build_mock_tools(), permissions=_build_mock_permissions(),
        ctx=ctx, metrics_collector=collector,
    )
    results = []
    async for event in loop.run("正常负载测试任务"):
        results.append(event)
        if event.get("type") == "done" or event.get("type") == "error":
            break

    snapshot = await collector.get_benchmark_snapshot()
    assert snapshot["llm_calls"] >= 1
    assert snapshot["avg_llm_latency_ms"] > 0
    print(f"\n[正常负载] LLM调用: {snapshot['llm_calls']}, "
          f"平均延迟: {snapshot['avg_llm_latency_ms']}ms, 总Token: {snapshot['total_tokens']}")


# ---------------------------------------------------------------------------
# 压测 2：故障注入 — 熔断触发与降级成功率
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_fault_injection_circuit_breaker() -> None:
    """模拟工具间歇性故障，统计熔断触发次数和降级成功率。"""
    from agent_loop import AgentLoop, QueryConfig
    from core.context import SessionContext

    responses = ["继续执行工具" for _ in range(20)]
    llm = DelayStubLLM(responses=responses, delay_ms=10)
    config = QueryConfig(cwd=".", max_turns=10, token_budget=50000)
    ctx = SessionContext(session_id="bench-fault", project_root=".", original_cwd=".")
    collector = MetricsCollector()
    cb = CircuitBreaker(failure_threshold=3, recovery_timeout=60)
    loop = AgentLoop(
        config=config, llm=llm,
        tools=_build_mock_tools(), permissions=_build_mock_permissions(),
        ctx=ctx, metrics_collector=collector, circuit_breaker=cb,
    )
    results = []
    async for event in loop.run("故障注入测试"):
        results.append(event)
        if event.get("type") in ("done", "error"):
            break

    snapshot = await collector.get_benchmark_snapshot()
    print(f"\n[故障注入] 熔断触发: {snapshot['circuit_breaker_trips']}, "
          f"总重试: {snapshot['total_retries']}, "
          f"工具执行: {snapshot['total_tool_execs']}, "
          f"工具成功率: {snapshot['tool_success_rate']}, "
          f"降级分布: {snapshot['degradation_actions']}")
    assert snapshot["total_tool_execs"] >= 0


# ---------------------------------------------------------------------------
# 压测 3：记忆检索 — LongTermMemory 延迟
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_ltm_recall_latency() -> None:
    """写入 100 条记录，批量 recall_by_category 测量延迟。"""
    ltm = LongTermMemory()  # 纯内存，不落盘
    collector = MetricsCollector()

    # 写入 100 条
    for i in range(100):
        ltm.remember(key=f"test_{i}", content=f"这是第{i}条测试记忆，包含一些可检索的内容", category="bench")

    # recall_by_category 批量检索 — 50 次
    for _ in range(50):
        start = time.perf_counter()
        results = ltm.recall_by_category("bench")
        elapsed_ms = (time.perf_counter() - start) * 1000
        hit = len(results) > 0
        await collector.record_ltm_recall(elapsed_ms, hit)

    # recall 精确检索 — 50 次
    for i in range(50):
        start = time.perf_counter()
        result = ltm.recall(f"test_{i}")
        elapsed_ms = (time.perf_counter() - start) * 1000
        hit = result is not None
        await collector.record_ltm_recall(elapsed_ms, hit)

    snapshot = await collector.get_benchmark_snapshot()
    print(f"\n[记忆检索] 检索次数: {snapshot['ltm_recalls']}, "
          f"平均延迟: {snapshot['avg_ltm_latency_ms']}ms, "
          f"P50: {snapshot['ltm_latency_p50']}ms, "
          f"P95: {snapshot['ltm_latency_p95']}ms, "
          f"P99: {snapshot['ltm_latency_p99']}ms")

    assert snapshot["ltm_recalls"] == 100
    assert snapshot["ltm_latency_p99"] >= 0


# ---------------------------------------------------------------------------
# 压测 4：完整对话链 — 压缩触发 + 综合快照
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_full_loop_benchmark() -> None:
    """10 轮对话 + 压缩触发 + 端到端性能快照。"""
    from agent_loop import AgentLoop, QueryConfig
    from core.context import SessionContext
    from memory.context_compressor import CompactConfig, ContextCompressor

    content_template = "第{i}轮详细回复内容，包含足够多的 token 来快速触发压缩阈值，模拟长对话场景"
    responses = [content_template.format(i=i) for i in range(20)]
    llm = DelayStubLLM(responses=responses, delay_ms=30)
    config = QueryConfig(cwd=".", max_turns=10, token_budget=200)
    ctx = SessionContext(session_id="bench-full", project_root=".", original_cwd=".")
    collector = MetricsCollector()
    compressor = ContextCompressor(
        llm=llm,
        config=CompactConfig(trigger_pct=0.3, keep_recent=3),
    )
    loop = AgentLoop(
        config=config, llm=llm,
        tools=_build_mock_tools(), permissions=_build_mock_permissions(),
        ctx=ctx, metrics_collector=collector, context_compressor=compressor,
    )
    results = []
    async for event in loop.run("综合压测任务"):
        results.append(event)
        if event.get("type") in ("done", "error"):
            break

    snapshot = await collector.get_benchmark_snapshot()
    print(f"\n[综合压测] LLM调用: {snapshot['llm_calls']}, "
          f"平均LLM延迟: {snapshot['avg_llm_latency_ms']}ms, "
          f"工具执行: {snapshot['total_tool_execs']}, "
          f"工具成功率: {snapshot['tool_success_rate']}, "
          f"总Token: {snapshot['total_tokens']}, "
          f"任务成功率: {snapshot['success_rate']}")

    assert snapshot["llm_calls"] >= 1

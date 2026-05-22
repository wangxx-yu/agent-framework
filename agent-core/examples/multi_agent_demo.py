"""多Agent协作演示 —— 展示 Planner → Executor → Reviewer → Coordinator 全流程"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv

from core.llm import LLMClient
from multi_agent import (
    AgentDescriptor,
    AgentRole,
    MultiAgentOrchestrator,
    OrchestrationConfig,
    TaskStatus,
)


class OfflineDemoLLM:
    """Deterministic LLM stub for running the demo without network/API dependencies."""

    model = "offline-demo"

    async def chat(self, messages, system_prompt="", tools=None, temperature=0.1, max_tokens=4096, tool_choice="auto"):
        content = self._response(messages[-1]["content"], system_prompt)
        return {
            "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 20, "total_tokens": 40},
        }

    def _response(self, prompt: str, system_prompt: str) -> str:
        if "Break the task into parallelizable sub-tasks" in prompt:
            return json.dumps(
                [
                    {"id": "1", "description": "梳理核心需求和约束", "assigned_role": "executor", "depends_on": []},
                    {"id": "2", "description": "给出方案、风险和实施建议", "assigned_role": "executor", "depends_on": []},
                ],
                ensure_ascii=False,
            )
        if "Reply PASS or FAIL" in prompt:
            return "PASS - 结果覆盖了任务要求。"
        if "Combine the outputs into a final answer" in prompt:
            return "离线演示汇总：Planner 完成拆解，两个 Executor 并行产出，Reviewer 通过，Coordinator 已合并结果。"
        return f"{system_prompt[:40]}：已完成分析，输出可执行建议、关键风险和下一步。"


def build_agents(task_zone: str) -> list[AgentDescriptor]:
    """根据任务类型构建 Agent 阵容"""
    return [
        AgentDescriptor(
            name="planner",
            role=AgentRole.PLANNER,
            system_prompt=f"你是{task_zone}领域任务规划专家。将用户需求分解为可并行的子任务，用JSON数组输出。"
            '格式: [{"id":"1","description":"...","assigned_role":"executor","depends_on":[]}]',
            capabilities=["task_decomposition", "parallelism"],
        ),
        AgentDescriptor(
            name="executor-a",
            role=AgentRole.EXECUTOR,
            system_prompt=f"你是{task_zone}领域的执行专家A。根据分配的任务给出专业详细的结果。",
            capabilities=["research", "analysis"],
        ),
        AgentDescriptor(
            name="executor-b",
            role=AgentRole.EXECUTOR,
            system_prompt=f"你是{task_zone}领域的执行专家B。根据分配的任务给出专业详细的结果。",
            capabilities=["coding", "writing"],
        ),
        AgentDescriptor(
            name="reviewer",
            role=AgentRole.REVIEWER,
            system_prompt="你是质量审查专家。验证执行结果是否满足任务要求，只回复 PASS 或 FAIL 并给出理由。",
            capabilities=["quality_check", "validation"],
        ),
        AgentDescriptor(
            name="coordinator",
            role=AgentRole.COORDINATOR,
            system_prompt=f"你是{task_zone}领域总协调。汇总所有子任务结果，给出条理清晰的最终输出。",
            capabilities=["synthesis", "reporting"],
        ),
    ]


def print_result(result):
    """格式化输出协作结果"""
    print("\n" + "=" * 60)
    print(f"  任务: {result.task_id}")
    print(f"  成功: {'YES' if result.success else 'NO'}")
    print(f"  总轮次: {result.total_turns}")
    print("=" * 60)

    for task in result.sub_tasks:
        icon = {"completed": "[OK]", "failed": "[FAIL]", "pending": "[..]", "blocked": "[BL]"}
        print(f"\n  {icon.get(task.status.value, '[?]')} {task.id}: {task.description[:80]}")
        if task.assigned_agent:
            print(f"      执行者: {task.assigned_agent}")
        if task.result and task.status == TaskStatus.COMPLETED:
            output = str(task.result)[:200].replace("\n", "\n      ")
            print(f"      结果: {output}")
        if task.error:
            print(f"      错误: {task.error[:150]}")

    if result.final_answer:
        print("\n  ── 最终答案 ──")
        print(f"  {result.final_answer[:500]}")
    print()


async def run_demo(task: str, task_zone: str = "通用", max_parallel: int = 3, *, offline: bool = True):
    load_dotenv()

    llm = OfflineDemoLLM() if offline else LLMClient()
    agents = build_agents(task_zone)
    config = OrchestrationConfig(max_parallel=max_parallel, agent_timeout=10.0 if offline else 60.0)

    orchestrator = MultiAgentOrchestrator(llm, agents, config)

    print(f"\n[任务]: {task}")
    print(f"[Agent阵容]: {[a.name for a in agents]}")
    print(f"[并行度]: {max_parallel}")
    print(f"[模式]: {'offline' if offline else 'real-llm'}")
    print("\n处理中...")

    result = await orchestrator.run(task)
    print_result(result)
    return result


TASKS = {
    "1": (
        "分析 Python 和 Go 在微服务场景下的优劣，给出技术选型建议",
        "技术选型",
    ),
    "2": (
        "设计一个电商订单系统的 API 接口，包括：创建订单、查询订单、取消订单、订单列表",
        "API设计",
    ),
    "3": (
        "帮我写一份 Redis 缓存最佳实践的总结，覆盖：缓存策略、过期策略、缓存穿透/击穿/雪崩的解决方案",
        "后端知识",
    ),
}

async def main():
    parser = argparse.ArgumentParser(description="Multi-Agent collaboration demo")
    parser.add_argument("--real-llm", action="store_true", help="Use the configured LLM instead of offline demo mode.")
    args = parser.parse_args()

    print("=" * 60)
    print(" Multi-Agent 协作演示")
    print("=" * 60)
    print("可用任务:")
    for k, (desc, _) in TASKS.items():
        print(f"  {k}. {desc[:60]}...")

    choice = input("\n选择任务 [1-3, 默认1]: ").strip() or "1"
    task_desc, task_zone = TASKS.get(choice, TASKS["1"])

    offline = not args.real_llm and os.getenv("MULTI_AGENT_DEMO_OFFLINE", "1") != "0"
    await run_demo(task_desc, task_zone, offline=offline)


if __name__ == "__main__":
    asyncio.run(main())

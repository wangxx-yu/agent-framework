from __future__ import annotations

# ruff: noqa: E402

import argparse
import asyncio
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

try:
    from .agent import create_ticket_agent, load_workflows
    from .config import CONFIG
    from .ticket_tools import (
        ClassifyTicketTool,
        GenerateReplyTool,
        LogTicketTool,
        SearchKnowledgeBaseTool,
        SendAlertTool,
    )
except ImportError:
    from agent import create_ticket_agent, load_workflows
    from config import CONFIG
    from ticket_tools import (
        ClassifyTicketTool,
        GenerateReplyTool,
        LogTicketTool,
        SearchKnowledgeBaseTool,
        SendAlertTool,
    )

from tools.registry import ToolRegistry
from workflow.engine import WorkflowEngine


def _build_workflow_tools() -> ToolRegistry:
    tools = ToolRegistry()
    tools.register(ClassifyTicketTool())
    tools.register(SearchKnowledgeBaseTool(kb_dir=str(CONFIG["knowledge_base_dir"])))
    tools.register(GenerateReplyTool())
    tools.register(LogTicketTool(log_dir=str(CONFIG["log_dir"])))
    tools.register(SendAlertTool())
    return tools


async def process_ticket(
    ticket_id: str,
    title: str,
    content: str,
    customer_name: str = "User",
    *,
    use_real_llm: bool = False,
):
    prompt = (
        "Process the following customer ticket.\n\n"
        f"Ticket ID: {ticket_id}\n"
        f"Title: {title}\n"
        f"Content: {content}\n"
        f"Customer: {customer_name}\n\n"
        "Follow the workflow: classify -> search KB -> generate reply -> log the result."
    )

    print(f"\n{'=' * 60}")
    print(f" Processing Ticket: {ticket_id} - {title}")
    print(f"{'=' * 60}\n")

    if not use_real_llm:
        workflows = load_workflows()
        workflow = workflows["ticket_auto_dispatch"]
        engine = WorkflowEngine(_build_workflow_tools())
        ctx = await engine.execute(
            workflow,
            {
                "ticket_id": ticket_id,
                "title": title,
                "content": content,
                "customer_name": customer_name,
            },
        )
        for step_id, result in ctx.step_results.items():
            status = "OK" if result.get("success", True) else "FAIL"
            print(f"  [{status}] {step_id}")
        reply = ctx.get("step_generate_reply.data.reply", "")
        print(f"\n Final Reply\n{reply}")
        return reply

    agent = create_ticket_agent()
    final_reply = ""
    async for event in agent.run(prompt):
        if event["type"] == "tool_results":
            for result in event.get("results", []):
                status = "OK" if getattr(result, "success", True) else "FAIL"
                print(f"  [{status}] Tool execution completed")
        elif event["type"] == "done":
            final_reply = event.get("content", "")
            print(f"\n Final Reply\n{final_reply}")
        elif event["type"] == "error":
            print(f"\n Error: {event['message']}")

    return final_reply


async def demo(*, use_real_llm: bool = False):
    test_tickets = [
        {
            "ticket_id": "TKT-001",
            "title": "Login page is unavailable",
            "content": "The team sees a 502 error on the login page and cannot work.",
            "customer_name": "Zhang",
        },
        {
            "ticket_id": "TKT-002",
            "title": "Need bulk export support",
            "content": "Exporting records one by one is too slow. Please add bulk export.",
            "customer_name": "Li",
        },
        {
            "ticket_id": "TKT-003",
            "title": "API returns 403",
            "content": "Calling /api/v1/users returns 403 even though the API key is correct.",
            "customer_name": "Wang",
        },
    ]

    for ticket in test_tickets:
        await process_ticket(**ticket, use_real_llm=use_real_llm)
        print("\n" + "-" * 40 + "\n")


async def main():
    parser = argparse.ArgumentParser(description="Ticket Agent demo")
    parser.add_argument(
        "--real-llm",
        action="store_true",
        help="Use the configured LLM instead of the deterministic local workflow runner.",
    )
    args = parser.parse_args()

    print("=" * 60)
    print(" Ticket Agent Demo")
    print(" Workflow: classify -> search KB -> generate reply -> log result")
    print("=" * 60)
    await demo(use_real_llm=args.real_llm)
    print("\n All demo tickets processed.")


if __name__ == "__main__":
    asyncio.run(main())

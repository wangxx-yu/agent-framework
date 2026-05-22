# ruff: noqa: E402
from __future__ import annotations

import sys
from pathlib import Path

AGENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from agent_loop import AgentLoop, QueryConfig
from context_enricher import ContextEnricher, StaticContextProvider
from core.context import SessionContext
from core.llm import LLMClient
from interrupts.interrupt import InterruptHandler
from monitoring import Monitor
from permissions.engine import Decision, PermissionEngine
from tools.registry import ToolRegistry
from workflow.engine import WorkflowEngine, WorkflowToolBridge
from workflow.schema import WorkflowDefinition

try:
    from .config import CONFIG
    from .ticket_tools import (
        ClassifyTicketTool,
        GenerateReplyTool,
        LogTicketTool,
        SearchKnowledgeBaseTool,
        SendAlertTool,
    )
except ImportError:
    from config import CONFIG
    from ticket_tools import (
        ClassifyTicketTool,
        GenerateReplyTool,
        LogTicketTool,
        SearchKnowledgeBaseTool,
        SendAlertTool,
    )


def load_workflows() -> dict[str, WorkflowDefinition]:
    workflows: dict[str, WorkflowDefinition] = {}
    for workflow_file in CONFIG["workflow_dir"].glob("*.yaml"):
        workflow = WorkflowDefinition.from_yaml(str(workflow_file))
        workflows[workflow.name] = workflow
    return workflows


def create_ticket_agent() -> AgentLoop:
    cwd = str(Path(__file__).resolve().parent)

    llm = LLMClient(
        api_key=CONFIG["llm_api_key"],
        base_url=CONFIG["llm_base_url"],
        model=CONFIG["llm_model"],
    )

    tools = ToolRegistry()
    tools.register(ClassifyTicketTool())
    tools.register(SearchKnowledgeBaseTool(kb_dir=str(CONFIG["knowledge_base_dir"])))
    tools.register(GenerateReplyTool())
    tools.register(LogTicketTool(log_dir=str(CONFIG["log_dir"])))
    tools.register(SendAlertTool())

    permissions = PermissionEngine()
    permissions.add_rule("classify_ticket", Decision.ALLOW)
    permissions.add_rule("search_kb", Decision.ALLOW)
    permissions.add_rule("generate_reply", Decision.ALLOW)
    permissions.add_rule("log_ticket", Decision.ALLOW)
    permissions.add_rule("send_alert", Decision.ALLOW)

    ctx = SessionContext(session_id="ticket_agent", project_root=cwd, original_cwd=cwd)

    workflows = load_workflows()
    workflow_engine = WorkflowEngine(tools)
    workflow_bridge = WorkflowToolBridge(workflow_engine, workflows)

    enricher = ContextEnricher()
    enricher.add_provider(
        StaticContextProvider(
            {
                "agent_type": "ticket_dispatch",
                "priority_levels": ["urgent", "high", "medium", "low"],
                "sla_response_minutes": 30,
                "current_queue_size": 12,
            }
        )
    )
    enricher.add_knowledge("Ticket system v3.2 supports auto classification and KB lookup.")
    enricher.add_decision("P0 tickets must receive a response within 15 minutes.")

    system_prompt = (
        "You are a ticket handling assistant. "
        "Use classify_ticket, search_kb, generate_reply, and log_ticket in that order. "
        "If a ticket is urgent, treat it as highest priority and keep the response professional and helpful."
    )

    return AgentLoop(
        config=QueryConfig(
            cwd=cwd,
            system_prompt=system_prompt,
            max_turns=CONFIG["max_turns"],
            token_budget=CONFIG["token_budget"],
            enable_workflow=True,
        ),
        llm=llm,
        tools=tools,
        permissions=permissions,
        ctx=ctx,
        interrupt_handler=InterruptHandler(),
        context_enricher=enricher,
        workflow_bridge=workflow_bridge,
        monitor=Monitor(log_dir=str(CONFIG["log_dir"])),
    )

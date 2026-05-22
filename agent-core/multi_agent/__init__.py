"""多Agent协作系统 —— 错误隔离 + 上下文隔离 + 任务板 + 编排器"""
from __future__ import annotations

from multi_agent.context_isolation import ContextIsolationManager, IsolatedContext
from multi_agent.dag import DAGNode, DAGResult, DAGValidator, sub_tasks_to_dag_nodes
from multi_agent.error_isolation import AgentExecutionResult, ErrorIsolationExecutor
from multi_agent.orchestrator import MultiAgentOrchestrator, OrchestrationConfig
from multi_agent.task_board import BoardSummary, TaskBoard
from multi_agent.types import (
    AgentDescriptor,
    AgentRole,
    CollaborationResult,
    SubTask,
    TaskStatus,
)

__all__ = [
    "AgentDescriptor",
    "AgentExecutionResult",
    "AgentRole",
    "BoardSummary",
    "CollaborationResult",
    "ContextIsolationManager",
    "DAGNode",
    "DAGResult",
    "DAGValidator",
    "ErrorIsolationExecutor",
    "IsolatedContext",
    "MultiAgentOrchestrator",
    "OrchestrationConfig",
    "SubTask",
    "sub_tasks_to_dag_nodes",
    "TaskBoard",
    "TaskStatus",
]

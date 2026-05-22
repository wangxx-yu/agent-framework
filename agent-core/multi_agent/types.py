"""多Agent协作类型定义"""

## 文件职责：多智能体类型定义：AgentDescriptor、SubTask、CollaborationResult 等
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class AgentRole(str, Enum):
    PLANNER = "planner"        # 规划者：分解任务
    EXECUTOR = "executor"      # 执行者：调用工具
    REVIEWER = "reviewer"      # 审查者：验证结果
    COORDINATOR = "coordinator"  # 协调者：汇总决策


class TaskStatus(str, Enum):
    PENDING = "pending"
    CLAIMED = "claimed"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    BLOCKED = "blocked"


@dataclass
class AgentDescriptor:
    """Agent 描述信息"""
    name: str
    role: AgentRole
    system_prompt: str
    capabilities: list[str] = field(default_factory=list)
    max_turns: int = 20
    token_budget: int = 50000


@dataclass
class SubTask:
    """子任务"""
    id: str
    description: str
    assigned_role: AgentRole | None = None
    assigned_agent: str | None = None
    status: TaskStatus = TaskStatus.PENDING
    depends_on: list[str] = field(default_factory=list)
    result: Any = None
    error: str | None = None
    attempts: int = 0
    max_attempts: int = 2


@dataclass
class CollaborationResult:
    """多Agent协作结果"""
    task_id: str
    success: bool
    sub_tasks: list[SubTask]
    final_answer: str = ""
    agent_outputs: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    total_turns: int = 0
    total_tokens: int = 0


@dataclass
class DebateRound:
    """单轮辩论记录"""
    round_num: int
    pro_argument: str   # 正方论点
    con_argument: str   # 反方论点
    pro_response: str = ""   # 正方对反方的回应
    con_response: str = ""   # 反方对正方的回应


@dataclass
class DebateResult:
    """多智能体对抗辩论结果"""
    topic: str
    rounds: list[DebateRound] = field(default_factory=list)
    verdict: str = ""           # Judge 终裁结论
    synthesis: str = ""         # 综合摘要
    pro_votes: list[str] = field(default_factory=list)   # 正方关键论点
    con_votes: list[str] = field(default_factory=list)   # 反方关键论点

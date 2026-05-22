"""工作流 DSL Schema —— YAML/JSON 格式的工作流描述定义"""

## 文件职责：工作流 Schema 数据模型定义
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class StepType(str, Enum):
    TOOL = "tool"
    CONDITION = "condition"
    PARALLEL = "parallel"
    FOREACH = "foreach"
    SUB_WORKFLOW = "sub_workflow"


class ConditionOp(str, Enum):
    EQ = "eq"
    NEQ = "neq"
    GT = "gt"
    LT = "lt"
    GTE = "gte"
    LTE = "lte"
    IN = "in"
    CONTAINS = "contains"
    EXISTS = "exists"


@dataclass
class Condition:
    """条件表达式"""
    field: str
    op: ConditionOp
    value: Any = None

    def evaluate(self, context) -> bool:
        val = self._resolve_field(context)
        if self.op == ConditionOp.EXISTS:
            return val is not None
        if self.op == ConditionOp.EQ:
            return val == self.value
        if self.op == ConditionOp.NEQ:
            return val != self.value
        if self.op == ConditionOp.CONTAINS:
            return self.value in (val or "")
        if self.op == ConditionOp.IN:
            return val in (self.value or [])
        if val is None:
            return False
        if self.op == ConditionOp.GT:
            return val > self.value
        if self.op == ConditionOp.LT:
            return val < self.value
        if self.op == ConditionOp.GTE:
            return val >= self.value
        if self.op == ConditionOp.LTE:
            return val <= self.value
        return False

    def _resolve_field(self, context) -> Any:
        # WorkflowContext 有 step_results 属性
        if hasattr(context, "step_results"):
            return context.get(self.field)
        # 普通 dict 按路径解析
        parts = self.field.split(".")
        current = context
        for part in parts:
            if isinstance(current, dict):
                current = current.get(part)
            else:
                return None
        return current


@dataclass
class ToolStep:
    """工具调用步骤"""
    tool: str
    params: dict[str, Any] = field(default_factory=dict)
    id: str = ""
    description: str = ""
    depends_on: list[str] = field(default_factory=list)
    retry: int = 1
    timeout: int = 120
    on_failure: str = "abort"  # abort | skip | continue

    @classmethod
    def from_dict(cls, data: dict) -> "ToolStep":
        return cls(
            id=data.get("id", ""),
            description=data.get("description", ""),
            tool=data["tool"],
            params=data.get("params", {}),
            depends_on=data.get("depends_on", []),
            retry=data.get("retry", 1),
            timeout=data.get("timeout", 120),
            on_failure=data.get("on_failure", "abort"),
        )


@dataclass
class ConditionStep:
    """条件分支步骤"""
    id: str = ""
    description: str = ""
    condition: Condition | None = None
    then_steps: list[WorkflowStep] = field(default_factory=list)
    else_steps: list[WorkflowStep] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict) -> "ConditionStep":
        cond_data = data.get("condition", {})
        condition = None
        if cond_data:
            condition = Condition(
                field=cond_data["field"],
                op=ConditionOp(cond_data["op"]),
                value=cond_data.get("value"),
            )
        return cls(
            id=data.get("id", ""),
            description=data.get("description", ""),
            condition=condition,
            then_steps=[WorkflowStep.from_dict(s) for s in data.get("then", [])],
            else_steps=[WorkflowStep.from_dict(s) for s in data.get("else", [])],
        )


@dataclass
class ParallelStep:
    """并行执行步骤"""
    id: str = ""
    description: str = ""
    branches: list[list[WorkflowStep]] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict) -> "ParallelStep":
        return cls(
            id=data.get("id", ""),
            description=data.get("description", ""),
            branches=[
                [WorkflowStep.from_dict(s) for s in branch]
                for branch in data.get("branches", [])
            ],
        )


@dataclass
class ForEachStep:
    """循环步骤"""
    id: str = ""
    description: str = ""
    items_from: str = ""  # 从上下文中获取列表的字段路径
    steps: list[WorkflowStep] = field(default_factory=list)
    max_concurrency: int = 1

    @classmethod
    def from_dict(cls, data: dict) -> "ForEachStep":
        return cls(
            id=data.get("id", ""),
            description=data.get("description", ""),
            items_from=data.get("items_from", ""),
            steps=[WorkflowStep.from_dict(s) for s in data.get("steps", [])],
            max_concurrency=data.get("max_concurrency", 1),
        )


@dataclass
class WorkflowStep:
    """工作流步骤 —— 联合类型"""
    type: StepType
    tool: ToolStep | None = None
    condition: ConditionStep | None = None
    parallel: ParallelStep | None = None
    foreach: ForEachStep | None = None
    id: str = ""
    description: str = ""

    @classmethod
    def from_dict(cls, data: dict) -> "WorkflowStep":
        step_type = StepType(data["type"])
        step = cls(
            type=step_type,
            id=data.get("id", ""),
            description=data.get("description", ""),
        )
        if step_type == StepType.TOOL:
            step.tool = ToolStep.from_dict(data)
        elif step_type == StepType.CONDITION:
            step.condition = ConditionStep.from_dict(data)
        elif step_type == StepType.PARALLEL:
            step.parallel = ParallelStep.from_dict(data)
        elif step_type == StepType.FOREACH:
            step.foreach = ForEachStep.from_dict(data)
        return step


@dataclass
class WorkflowDefinition:
    """工作流定义"""
    name: str
    version: str = "1.0"
    description: str = ""
    inputs: dict[str, Any] = field(default_factory=dict)
    steps: list[WorkflowStep] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict) -> "WorkflowDefinition":
        return cls(
            name=data["name"],
            version=data.get("version", "1.0"),
            description=data.get("description", ""),
            inputs=data.get("inputs", {}),
            steps=[WorkflowStep.from_dict(s) for s in data.get("steps", [])],
        )

    @classmethod
    def from_yaml(cls, path: str) -> "WorkflowDefinition":
        import yaml

        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return cls.from_dict(data)

    @classmethod
    def from_json(cls, path: str) -> "WorkflowDefinition":
        import json

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)

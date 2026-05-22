"""人机协同控制器 —— 三模式 + 超时升级 + 策略规则

模式定义：
- AUTO：Agent 自主执行，无需人工干预
- APPROVAL：高风险动作（如 file_edit/bash）需人工批准
- FULL_REVIEW：所有动作都必须经过人工审查

超时升级链：等待 → 自动跳过 → 自动批准 → 自动拒绝 → 通知上级
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum


class HITLMode(str, Enum):
    AUTO = "auto"               # Agent 自主，不中断
    APPROVAL = "approval"       # 高风险动作需批准
    FULL_REVIEW = "full_review" # 所有动作都需审查


class EscalationPolicy(str, Enum):
    SKIP = "skip"               # 超时后跳过该操作
    AUTO_APPROVE = "auto_approve"  # 超时后自动批准
    AUTO_DENY = "auto_deny"        # 超时后自动拒绝
    ESCALATE = "escalate"          # 超时后通知上级


@dataclass
class HITLRule:
    tool_name: str
    mode: HITLMode
    timeout_ms: int = 30000
    escalation: EscalationPolicy = EscalationPolicy.SKIP

    def matches(self, tool_name: str) -> bool:
        if self.tool_name == "*":
            return True
        if self.tool_name.endswith("*"):
            return tool_name.startswith(self.tool_name[:-1])
        return self.tool_name == tool_name


class HumanInTheLoop:
    """人机协同控制器

    提供工具级 HITL 模式配置和超时升级策略。
    集成到 AgentLoop._check_permissions() 中，替代默认的 bare Interrupt 逻辑。
    """

    def __init__(
        self,
        default_mode: HITLMode = HITLMode.AUTO,
        default_timeout_ms: int = 30000,
        default_escalation: EscalationPolicy = EscalationPolicy.SKIP,
    ):
        self.default_mode = default_mode
        self.default_timeout_ms = default_timeout_ms
        self.default_escalation = default_escalation
        self._rules: list[HITLRule] = []
        self._interrupt_timestamps: dict[str, float] = {}

    def add_rule(
        self,
        tool_name: str,
        mode: HITLMode,
        timeout_ms: int | None = None,
        escalation: EscalationPolicy | None = None,
    ):
        """添加工具级 HITL 规则。支持 '*' 通配符和 'prefix*' 前缀匹配。"""
        self._rules.append(HITLRule(
            tool_name=tool_name,
            mode=mode,
            timeout_ms=timeout_ms or self.default_timeout_ms,
            escalation=escalation or self.default_escalation,
        ))

    def get_rule(self, tool_name: str) -> HITLRule:
        """获取工具的 HITL 规则。按注册顺序匹配，未匹配时返回默认规则。"""
        for rule in self._rules:
            if rule.matches(tool_name):
                return rule
        return HITLRule(
            tool_name=tool_name,
            mode=self.default_mode,
            timeout_ms=self.default_timeout_ms,
            escalation=self.default_escalation,
        )

    def should_interrupt(self, tool_name: str, _tool_args: dict) -> tuple[bool, HITLMode, int]:
        """判断是否应为该工具调用创建中断。

        返回 (should_interrupt, mode, timeout_ms)。
        """
        rule = self.get_rule(tool_name)
        if rule.mode == HITLMode.AUTO:
            return False, rule.mode, 0
        return True, rule.mode, rule.timeout_ms

    def record_interrupt_created(self, interrupt_id: str):
        """记录中断创建时间戳，用于超时判断。"""
        self._interrupt_timestamps[interrupt_id] = time.time()

    def check_timeout(self, interrupt_id: str, tool_name: str) -> EscalationPolicy | None:
        """检查中断是否超时。返回应执行的升级策略，未超时返回 None。"""
        created_at = self._interrupt_timestamps.get(interrupt_id)
        if created_at is None:
            return None
        rule = self.get_rule(tool_name)
        elapsed_ms = (time.time() - created_at) * 1000
        if elapsed_ms > rule.timeout_ms:
            self._interrupt_timestamps.pop(interrupt_id, None)
            return rule.escalation
        return None

    def clear_interrupt(self, interrupt_id: str):
        """清理中断时间戳。"""
        self._interrupt_timestamps.pop(interrupt_id, None)
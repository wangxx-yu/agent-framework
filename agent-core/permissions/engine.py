"""权限引擎 —— 纯逻辑，不依赖 I/O 或 UI

支持两级规则：
1. 工具级（tool-level）：当前已有的 add_rule + check
2. 参数级（param-level）：add_param_rule + check_param，用于参数白名单/黑名单
"""

## 文件职责：权限引擎：工具调用前的权限检查与决策（ALLOW/DENY/ASK）
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from enum import Enum


class Decision(str, Enum):
    ALLOW = "allow"
    DENY = "deny"
    ASK = "ask"


@dataclass
class PermissionRule:
    pattern: str
    decision: Decision


@dataclass
class ParamRule:
    tool_name: str
    param_name: str
    pattern: str  # regex pattern for allowed values
    decision: Decision


@dataclass
class OutputRule:
    tool_pattern: str  # glob-style: "*" or "read_file" or "db_*"
    field_name: str  # "*" means all fields
    pattern: str  # regex for sensitive content to detect/mask
    action: str  # "mask" | "deny" | "warn"
    replacement: str = "***REDACTED***"


class PermissionEngine:
    def __init__(self):
        self.rules: list[PermissionRule] = []
        self._param_rules: list[ParamRule] = []
        self._output_rules: list[OutputRule] = []

    # ── Tool-level rules (existing) ──────────────────────

    def add_rule(self, pattern: str, decision: Decision):
        self.rules.append(PermissionRule(pattern=pattern, decision=decision))

    def check(self, tool_name: str) -> Decision:
        for rule in self.rules:
            if self._match(rule.pattern, tool_name):
                return rule.decision
        return Decision.ASK

    @staticmethod
    def _match(pattern: str, name: str) -> bool:
        if pattern == "*":
            return True
        if pattern.endswith("*"):
            return name.startswith(pattern[:-1])
        return pattern == name

    # ── Param-level rules (new) ──────────────────────────

    def add_param_rule(self, tool_name: str, param_name: str, pattern: str, decision: Decision):
        """添加参数级权限规则。pattern 为正则表达式，匹配参数值。"""
        self._param_rules.append(ParamRule(tool_name, param_name, pattern, decision))

    def check_param(self, tool_name: str, param_name: str, value: str) -> Decision:
        """检查特定工具的参数值是否违反参数级规则。先匹配 deny 规则，再匹配 allow 规则。"""
        for rule in self._param_rules:
            if rule.decision != Decision.DENY:
                continue
            if self._match(rule.tool_name, tool_name) and rule.param_name == param_name:
                if re.search(rule.pattern, value):
                    return Decision.DENY
        for rule in self._param_rules:
            if rule.decision != Decision.ALLOW:
                continue
            if self._match(rule.tool_name, tool_name) and rule.param_name == param_name:
                if not re.search(rule.pattern, value):
                    return Decision.DENY
        return Decision.ALLOW

    # ── Dynamic validation helpers ───────────────────────

    @staticmethod
    def validate_file_path(value: str, project_root: str) -> tuple[bool, str]:
        """防止路径遍历：检查文件路径是否在项目根目录内。"""
        try:
            resolved = os.path.normpath(os.path.join(project_root, value))
            if not resolved.startswith(os.path.normpath(project_root)):
                return False, f"路径遍历拒绝: {value}"
            if ".." in value.split(os.sep):
                return False, f"路径包含 '..' 已拒绝: {value}"
            return True, ""
        except Exception:
            return False, f"路径解析失败: {value}"

    _DANGEROUS_CMD_PATTERNS = re.compile(
        r"(rm\s+-rf\s+/|sudo\s+|DROP\s+TABLE|DELETE\s+FROM|mkfs\.|dd\s+if=|shutdown|reboot|chmod\s+777)",
        re.IGNORECASE,
    )

    @classmethod
    def validate_bash_command(cls, value: str) -> tuple[bool, str]:
        """检测危险命令模式。"""
        if cls._DANGEROUS_CMD_PATTERNS.search(value):
            return False, f"命令包含危险模式已拒绝: {value[:80]}"
        return True, ""

    # ── Output-level rules ───────────────────────────────

    # Predefined sensitive data patterns
    _SENSITIVE_PATTERNS: dict[str, str] = {
        "email": r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}",
        "phone_cn": r"1[3-9]\d{9}",
        "credit_card": r"\b(?:\d[ -]*?){13,16}\b",
        "api_key": r"(?:sk|api[_-]?key|token|secret)[=:-]\s*[\w-]{20,}",
        "jwt": r"eyJ[a-zA-Z0-9_\-]{10,}\.[a-zA-Z0-9_\-]{10,}\.[a-zA-Z0-9_\-]{10,}",
        "ipv4": r"\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b",
        "ssn": r"\b\d{3}-\d{2}-\d{4}\b",
    }

    @classmethod
    def default_output_rules(cls) -> list[OutputRule]:
        """返回一组推荐的生产环境输出规则。"""
        return [
            OutputRule("*", "*", cls._SENSITIVE_PATTERNS["api_key"], "mask"),
            OutputRule("*", "*", cls._SENSITIVE_PATTERNS["jwt"], "mask"),
            OutputRule("*", "*", cls._SENSITIVE_PATTERNS["credit_card"], "mask"),
            OutputRule("*", "*", cls._SENSITIVE_PATTERNS["ssn"], "mask"),
        ]

    def add_output_rule(self, tool_pattern: str, field_name: str, pattern: str, action: str = "mask", replacement: str = "***REDACTED***"):
        """添加输出侧参数级权限规则。"""
        self._output_rules.append(OutputRule(tool_pattern, field_name, pattern, action, replacement))

    def check_output(self, tool_name: str, data: object) -> list[dict]:
        """检查工具输出是否违反输出规则。返回违规列表。"""
        violations: list[dict] = []
        data_str = json.dumps(data, ensure_ascii=False, default=str) if not isinstance(data, str) else str(data)

        for rule in self._output_rules:
            if not self._match_output_tool(rule.tool_pattern, tool_name):
                continue
            if re.search(rule.pattern, data_str):
                violations.append({
                    "tool_name": tool_name,
                    "pattern": rule.pattern,
                    "action": rule.action,
                    "matches": [m.group() for m in re.finditer(rule.pattern, data_str)][:5],
                })
        return violations

    def sanitize_output(self, tool_name: str, data: object) -> object:
        """按输出规则脱敏工具返回值。返回脱敏后的数据（JSON 串或原值）。"""
        if data is None:
            return None

        if not self._output_rules:
            return data

        if isinstance(data, str):
            result_str = data
        else:
            try:
                result_str = json.dumps(data, ensure_ascii=False, default=str)
            except (TypeError, ValueError):
                return data

        original = result_str
        for rule in self._output_rules:
            if not self._match_output_tool(rule.tool_pattern, tool_name):
                continue
            if rule.action == "mask":
                result_str = re.sub(rule.pattern, rule.replacement, result_str)

        if result_str == original:
            return data

        try:
            return json.loads(result_str)
        except (json.JSONDecodeError, TypeError):
            return result_str

    @staticmethod
    def _match_output_tool(pattern: str, name: str) -> bool:
        if pattern == "*":
            return True
        if pattern.endswith("*"):
            return name.startswith(pattern[:-1])
        return pattern == name

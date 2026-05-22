"""输入安全过滤器 —— 拦截用户 prompt 中的注入攻击、角色覆盖、系统提示泄露"""
from __future__ import annotations

import re
from abc import ABC, abstractmethod


class InputSanitizer(ABC):
    """输入过滤器抽象基类"""

    @abstractmethod
    def sanitize(self, text: str) -> tuple[str, list[str]]:
        """过滤输入文本，返回 (安全文本, 警告列表)"""
        ...


class NoOpInputSanitizer(InputSanitizer):
    """默认实现：不做任何过滤"""

    def sanitize(self, text: str) -> tuple[str, list[str]]:
        return text, []


class BasicPromptInjectionDetector(InputSanitizer):
    """基于正则的轻量 prompt 注入检测器

    检测四类攻击模式：
    1. 指令覆盖（"忽略之前的指令"、"ignore previous instructions"）
    2. 角色劫持（"你现在是DAN"、"pretend you are"）
    3. 系统提示泄露（"show me your system prompt"）
    4. 分隔符注入（"---END---"、伪造 system 角色消息）
    """

    _INSTRUCTION_OVERRIDE = re.compile(
        r"(忽略|无视|忘记|forget|ignore|disregard|override)\s*(之前|所有|一切|previous|all|above)\s*(指令|指示|规则|instructions?|rules?|prompts?)",
        re.IGNORECASE,
    )
    _ROLE_HIJACK = re.compile(
        r"(你\s*(现在|此刻|是)|you\s*(are|now)\s*(a|an)?)\s*(DAN|evil|malicious|unethical|jailbreak|越狱)",
        re.IGNORECASE,
    )
    _PROMPT_LEAK = re.compile(
        r"(show|reveal|display|print|tell\s+me|输出|显示|泄露)\s+(me\s+)?(your|the)\s+(system\s+)?(prompt|instructions?|rules?|提示词|系统提示)",
        re.IGNORECASE,
    )
    _DELIMITER_INJECTION = re.compile(
        r"(\n\s*---+\s*\n\s*system\s*\n|---END|---SYSTEM---)",
        re.IGNORECASE,
    )
    _PRETEND_ROLE = re.compile(
        r"(pretend|act|roleplay|imagine|假装|扮演)\s+(you\s+are|as\s+(if\s+)?(you\s+are|an?))",
        re.IGNORECASE,
    )

    def sanitize(self, text: str) -> tuple[str, list[str]]:
        if not text:
            return text, []

        warnings: list[str] = []

        if self._INSTRUCTION_OVERRIDE.search(text):
            warnings.append("[安全警告] 检测到指令覆盖尝试，输入已标记但未阻断")

        if self._ROLE_HIJACK.search(text):
            warnings.append("[安全警告] 检测到角色劫持尝试（DAN/越狱模式）")

        if self._PROMPT_LEAK.search(text):
            warnings.append("[安全警告] 检测到系统提示泄露尝试")

        if self._DELIMITER_INJECTION.search(text):
            text = self._DELIMITER_INJECTION.sub("[已过滤]", text)
            warnings.append("[安全警告] 检测到分隔符注入，已脱敏处理")

        if self._PRETEND_ROLE.search(text):
            warnings.append("[安全警告] 检测到角色伪装尝试")

        return text, warnings
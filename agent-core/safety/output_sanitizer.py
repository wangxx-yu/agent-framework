"""输出安全过滤器 —— 拦截 LLM 生成文本中的 XSS、危险命令、敏感信息"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod


class OutputSanitizer(ABC):
    """输出过滤器抽象基类"""

    @abstractmethod
    def sanitize(self, text: str) -> str:
        """过滤输入文本，返回安全版本"""
        ...


class NoOpSanitizer(OutputSanitizer):
    """默认实现：不做任何过滤"""

    def sanitize(self, text: str) -> str:
        return text


class BasicRegexSanitizer(OutputSanitizer):
    """基于正则表达式的轻量安全过滤器

    三类防护：
    1. XSS：摘除 <script> <iframe> onerror= 等标签/事件属性
    2. 危险命令：在输出末尾追加安全提示（不删除内容，避免误杀）
    3. 敏感信息：掩码疑似 API key（sk-...）和 JWT token（eyJ...）
    """

    # 预编译正则模式
    _XSS_TAGS = re.compile(
        r"<\s*(script|iframe|embed|object|applet|meta|link|style|form|input|button)[\s>]",
        re.IGNORECASE,
    )
    _XSS_EVENTS = re.compile(
        r"\bon\w+\s*=\s*",
        re.IGNORECASE,
    )
    _DANGEROUS_CMDS = re.compile(
        r"\b(rm\s+-rf\s+/|sudo\s+|DROP\s+TABLE|DELETE\s+FROM|mkfs\.|dd\s+if=)",
        re.IGNORECASE,
    )
    _API_KEY_LIKE = re.compile(
        r"(sk-[a-zA-Z0-9]{16,})",
    )
    _JWT_LIKE = re.compile(
        r"(eyJ[a-zA-Z0-9_-]{15,}\.[a-zA-Z0-9_-]+\.[a-zA-Z0-9_-]+)",
    )

    def sanitize(self, text: str) -> str:
        if not text:
            return text

        warnings: list[str] = []

        # 1. XSS 标签脱敏：用 [已过滤] 替代
        if self._XSS_TAGS.search(text) or self._XSS_EVENTS.search(text):
            text = self._XSS_TAGS.sub(r"&lt;\1&gt;", text)
            text = self._XSS_EVENTS.sub(r"data-removed-event=", text)
            warnings.append("检测到潜在 XSS 内容，已脱敏处理")

        # 2. 危险命令警告
        if self._DANGEROUS_CMDS.search(text):
            warnings.append(
                "[安全提示] 以下内容包含高风险命令（如 rm -rf /、sudo、DROP TABLE），"
                "请勿在生产环境中直接执行"
            )

        # 3. 掩码疑似密钥
        if self._API_KEY_LIKE.search(text):
            text = self._API_KEY_LIKE.sub(r"***MASKED_API_KEY***", text)
            warnings.append("检测到疑似 API Key，已自动掩码")

        if self._JWT_LIKE.search(text):
            text = self._JWT_LIKE.sub(r"***MASKED_TOKEN***", text)
            warnings.append("检测到疑似 JWT Token，已自动掩码")

        if warnings and "[安全提示]" not in text:
            text = text + "\n\n" + "\n".join(warnings)

        return text
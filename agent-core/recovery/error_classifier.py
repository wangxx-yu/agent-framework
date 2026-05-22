"""错误分类器 —— 区分可重试/不可重试/降级错误"""

## 文件职责：错误分类器：根据异常类型和消息判定错误类别
from __future__ import annotations

import asyncio
from enum import Enum


class ErrorCategory(str, Enum):
    RETRYABLE = "retryable"            # 瞬时故障，重试可恢复
    DEGRADABLE = "degradable"          # 可降级处理
    FATAL = "fatal"                    # 不可恢复
    PERMISSION = "permission"          # 权限不足
    TIMEOUT = "timeout"                # 超时
    RESOURCE = "resource"              # 资源不足


class ErrorClassifier:
    """根据错误特征自动分类 —— 检查异常类型 + 消息内容"""

    # 按异常类型直接分类
    RETRYABLE_EXCEPTIONS = (
        ConnectionError, TimeoutError, ConnectionRefusedError,
        ConnectionResetError, ConnectionAbortedError,
    )

    RETRYABLE_PATTERNS = [
        "timeout", "timed out", "connection reset", "connection refused",
        "too many requests", "rate limit", "service unavailable",
        "temporarily", "try again", "retry", "transient",
        "network", "unreachable", "busy",
    ]
    DEGRADABLE_PATTERNS = [
        "not found", "no such file", "does not exist",
        "empty result", "no match", "no data",
    ]
    PERMISSION_PATTERNS = [
        "permission denied", "access denied", "forbidden",
        "not allowed", "unauthorized",
    ]

    @classmethod
    def classify(cls, error: str | Exception) -> ErrorCategory:
        # 1. 按异常类型判断
        if isinstance(error, Exception):
            if isinstance(error, cls.RETRYABLE_EXCEPTIONS):
                return ErrorCategory.RETRYABLE
            if isinstance(error, (asyncio.TimeoutError,)):
                return ErrorCategory.TIMEOUT
            if isinstance(error, (PermissionError,)):
                return ErrorCategory.PERMISSION
            if isinstance(error, (FileNotFoundError,)):
                return ErrorCategory.DEGRADABLE

        msg = str(error).lower()

        # 2. 按消息内容判断
        for p in cls.PERMISSION_PATTERNS:
            if p in msg:
                return ErrorCategory.PERMISSION

        for p in cls.RETRYABLE_PATTERNS:
            if p in msg:
                return ErrorCategory.RETRYABLE

        for p in cls.DEGRADABLE_PATTERNS:
            if p in msg:
                return ErrorCategory.DEGRADABLE

        if "timeout" in msg or "timed" in msg:
            return ErrorCategory.TIMEOUT

        if "memory" in msg or "disk" in msg or "space" in msg:
            return ErrorCategory.RESOURCE

        return ErrorCategory.FATAL

    @classmethod
    def is_retryable(cls, error: str | Exception) -> bool:
        return cls.classify(error) in (ErrorCategory.RETRYABLE, ErrorCategory.TIMEOUT)

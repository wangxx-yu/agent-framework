"""链路追踪 —— @trace 装饰器，自动记录函数耗时、参数摘要、异常，输出 JSON 日志

审计日志防篡改：可选的 HMAC 签名，写入日志时追加签名行，验证时检测篡改。
"""

## 文件职责：执行追踪器：函数调用链的 span 记录与耗时统计
from __future__ import annotations

import asyncio
import contextvars
import functools
import hashlib
import hmac
import inspect
import json
import time
from pathlib import Path

# 用于跨装饰器/函数传播 request_id
_request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("tracer_request_id", default="")


class Tracer:
    def __init__(self, log_path: str | Path | None = None, *, hmac_key: bytes | None = None):
        self.log_path = Path(log_path) if log_path else None
        self.traces: list[dict] = []
        self._enabled = True
        self._hmac_key = hmac_key

    def enable(self):
        self._enabled = True

    def disable(self):
        self._enabled = False

    def set_request_id(self, request_id: str) -> None:
        """设置当前上下文的 request_id，供后续 trace 记录自动使用。"""
        _request_id_var.set(request_id)

    def trace(self, name: str | None = None):
        """装饰器：追踪函数执行"""

        def decorator(func):
            @functools.wraps(func)
            async def async_generator_wrapper(*args, **kwargs):
                if not self._enabled:
                    async for item in func(*args, **kwargs):
                        yield item
                    return
                trace_name = name or f"{func.__module__}.{func.__qualname__}"
                start = time.time()
                params_summary = self._summarize_args(args, kwargs)
                try:
                    async for item in func(*args, **kwargs):
                        yield item
                    elapsed = time.time() - start
                    self._record(trace_name, "success", elapsed, params_summary)
                except Exception as e:
                    elapsed = time.time() - start
                    self._record(trace_name, "error", elapsed, params_summary, str(e))
                    raise

            @functools.wraps(func)
            async def async_wrapper(*args, **kwargs):
                if not self._enabled:
                    return await func(*args, **kwargs)
                trace_name = name or f"{func.__module__}.{func.__qualname__}"
                start = time.time()
                params_summary = self._summarize_args(args, kwargs)
                try:
                    result = await func(*args, **kwargs)
                    elapsed = time.time() - start
                    self._record(trace_name, "success", elapsed, params_summary)
                    return result
                except Exception as e:
                    elapsed = time.time() - start
                    self._record(trace_name, "error", elapsed, params_summary, str(e))
                    raise

            @functools.wraps(func)
            def sync_wrapper(*args, **kwargs):
                if not self._enabled:
                    return func(*args, **kwargs)
                trace_name = name or f"{func.__module__}.{func.__qualname__}"
                start = time.time()
                params_summary = self._summarize_args(args, kwargs)
                try:
                    result = func(*args, **kwargs)
                    elapsed = time.time() - start
                    self._record(trace_name, "success", elapsed, params_summary)
                    return result
                except Exception as e:
                    elapsed = time.time() - start
                    self._record(trace_name, "error", elapsed, params_summary, str(e))
                    raise

            if inspect.isasyncgenfunction(func):
                return async_generator_wrapper
            if asyncio.iscoroutinefunction(func):
                return async_wrapper
            return sync_wrapper

        return decorator

    def _record(self, name: str, status: str, elapsed: float, params: str, error: str = ""):
        entry = {
            "name": name,
            "status": status,
            "elapsed_ms": round(elapsed * 1000, 2),
            "params": params[:500],
            "error": error[:500],
            "timestamp": time.time(),
            "request_id": _request_id_var.get(),
        }
        self.traces.append(entry)
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            line = json.dumps(entry, ensure_ascii=False) + "\n"
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(line)
                if self._hmac_key:
                    sig = hmac.new(self._hmac_key, line.encode(), hashlib.sha256).hexdigest()
                    f.write(f"#HMAC:{sig}\n")

    @staticmethod
    def _summarize_args(args: tuple, kwargs: dict) -> str:
        parts = []
        for a in args[:3]:
            s = str(a)
            parts.append(s[:100])
        for k, v in list(kwargs.items())[:3]:
            parts.append(f"{k}={str(v)[:100]}")
        return ", ".join(parts)


# 全局默认 Tracer
_default_tracer = Tracer()


def trace(name: str | None = None):
    """快捷装饰器：使用全局默认 Tracer"""
    return _default_tracer.trace(name)

"""熔断器 —— 每工具独立计数，连续失败 N 次自动熔断该工具"""

## 文件职责：熔断器：连续失败阈值触发断路，防止级联故障
from __future__ import annotations

import time
from enum import Enum
from typing import Callable


class CircuitState(Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreakerOpenError(Exception):
    pass


class CircuitBreaker:
    """每工具独立熔断器 —— 工具A失败不影响工具B"""

    def __init__(
        self,
        failure_threshold: int = 3,
        recovery_timeout: float = 60.0,
        on_trip: Callable[[str], None] | None = None,
    ):
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.on_trip = on_trip
        self._tool_states: dict[str, dict] = {}

    async def execute(self, tool_name: str, action):
        state = self._get_state(tool_name)

        if state["circuit"] == CircuitState.OPEN:
            if time.time() - state["last_failure"] > self.recovery_timeout:
                state["circuit"] = CircuitState.HALF_OPEN
            else:
                raise CircuitBreakerOpenError(
                    f"熔断器开启 [{tool_name}]。连续失败 {state['failures']} 次。"
                    f"等待 {self.recovery_timeout}s 后可尝试恢复。"
                )
        try:
            result = await action()
            self._on_success(tool_name)
            return result
        except Exception:
            self._on_failure(tool_name)
            raise

    def _get_state(self, tool_name: str) -> dict:
        if tool_name not in self._tool_states:
            self._tool_states[tool_name] = {
                "circuit": CircuitState.CLOSED,
                "failures": 0,
                "last_failure": 0.0,
            }
        return self._tool_states[tool_name]

    def _on_success(self, tool_name: str):
        self._tool_states.pop(tool_name, None)

    def _on_failure(self, tool_name: str):
        state = self._get_state(tool_name)
        state["failures"] += 1
        state["last_failure"] = time.time()
        if state["failures"] >= self.failure_threshold and state["circuit"] != CircuitState.OPEN:
            state["circuit"] = CircuitState.OPEN
            if self.on_trip:
                self.on_trip(tool_name)

    @property
    def state(self) -> CircuitState:
        """全局状态：所有工具都 OPEN 才算 OPEN"""
        if not self._tool_states:
            return CircuitState.CLOSED
        if all(s["circuit"] == CircuitState.OPEN for s in self._tool_states.values()):
            return CircuitState.OPEN
        return CircuitState.CLOSED

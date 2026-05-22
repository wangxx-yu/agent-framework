from __future__ import annotations

## 文件职责：中断管理：工具审批、人工确认等暂停-恢复机制

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class InterruptType(str, Enum):
    PERMISSION_ASK = "permission_ask"
    TOOL_APPROVAL = "tool_approval"
    CLARIFICATION = "clarification"
    CONFIRMATION = "confirmation"


@dataclass
class Interrupt:
    type: InterruptType
    tool_name: str = ""
    args: dict[str, Any] = field(default_factory=dict)
    message: str = ""
    session_id: str = ""
    interrupt_id: str = ""

    def to_dict(self) -> dict:
        return {
            "type": self.type.value,
            "tool_name": self.tool_name,
            "args": self.args,
            "message": self.message,
            "session_id": self.session_id,
            "interrupt_id": self.interrupt_id,
        }


class InterruptHandler:
    def __init__(self):
        self._pending: dict[str, Interrupt] = {}
        self._resolved: dict[str, dict] = {}
        self._counter = 0

    def create(
        self,
        interrupt_type: InterruptType,
        tool_name: str = "",
        args: dict | None = None,
        message: str = "",
        session_id: str = "",
    ) -> Interrupt:
        self._counter += 1
        interrupt = Interrupt(
            type=interrupt_type,
            tool_name=tool_name,
            args=args or {},
            message=message,
            session_id=session_id,
            interrupt_id=f"int_{self._counter}",
        )
        self._pending[interrupt.interrupt_id] = interrupt
        return interrupt

    def resolve(self, interrupt_id: str, decision: bool, data: dict | None = None) -> dict:
        interrupt = self._pending.pop(interrupt_id, None)
        if not interrupt:
            return {"resolved": False, "error": f"Interrupt not found: {interrupt_id}"}

        resolution = {
            "resolved": True,
            "interrupt": interrupt.to_dict(),
            "decision": decision,
            "data": data or {},
        }
        self._resolved[interrupt_id] = resolution
        return resolution

    def get_pending(self, session_id: str = "") -> list[Interrupt]:
        if session_id:
            return [interrupt for interrupt in self._pending.values() if interrupt.session_id == session_id]
        return list(self._pending.values())

    def has_pending(self, session_id: str = "") -> bool:
        return len(self.get_pending(session_id)) > 0

    def resume_with_decision(self, interrupt_id: str, decision: bool, data: dict | None = None) -> dict:
        return self.resolve(interrupt_id, decision, data)

    def consume_resolution(self, interrupt_id: str) -> dict | None:
        return self._resolved.pop(interrupt_id, None)

    def clear_session(self, session_id: str):
        pending_ids = [
            interrupt_id
            for interrupt_id, interrupt in self._pending.items()
            if interrupt.session_id == session_id
        ]
        for interrupt_id in pending_ids:
            self._pending.pop(interrupt_id, None)

        resolved_ids = [
            interrupt_id
            for interrupt_id, resolution in self._resolved.items()
            if resolution.get("interrupt", {}).get("session_id") == session_id
        ]
        for interrupt_id in resolved_ids:
            self._resolved.pop(interrupt_id, None)

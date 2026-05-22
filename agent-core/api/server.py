from __future__ import annotations

## 文件职责：FastAPI 服务器启动与生命周期管理

import os
import time
import traceback
from typing import AsyncGenerator

from api.routes import create_router
from api.schemas import (
    DEFAULT_MAX_TURNS,
    DEFAULT_SYSTEM_PROMPT,
    ChatRequest,
    ChatResponse,
    SessionInfo,
)
from context_enricher import ContextEnricher
from core.context import SessionContext
from core.llm import LLMClient
from interrupts.interrupt import Interrupt, InterruptHandler
from monitoring import Monitor
from permissions.engine import PermissionEngine
from safety.circuit_breaker import CircuitBreaker
from storage.interface import MessageStore
from tools.registry import ToolRegistry
from workflow.engine import WorkflowToolBridge

if False:  # pragma: no cover
    from agent_loop import AgentLoop


class AgentService:
    def __init__(
        self,
        llm: LLMClient,
        tools: ToolRegistry,
        permissions: PermissionEngine,
        *,
        cwd: str = "",
        interrupt_handler: InterruptHandler | None = None,
        context_enricher: ContextEnricher | None = None,
        workflow_bridge: WorkflowToolBridge | None = None,
        circuit_breaker: CircuitBreaker | None = None,
        message_store: MessageStore | None = None,
        monitor: Monitor | None = None,
        token_budget: int = 200_000,
        tenant_id: str = "",
    ):
        self.llm = llm
        self.tools = tools
        self.permissions = permissions
        self._cwd = cwd or os.getcwd()
        self._token_budget = token_budget
        self._tenant_id = tenant_id
        self.interrupts = interrupt_handler or InterruptHandler()
        self.context_enricher = context_enricher
        self.workflow_bridge = workflow_bridge
        self.circuit_breaker = circuit_breaker or CircuitBreaker()
        self.message_store = message_store
        self.monitor = monitor or Monitor()
        self._loops: dict[str, "AgentLoop"] = {}
        self._sessions: dict[str, SessionContext] = {}
        self._session_activity: dict[str, float] = {}

    @property
    def model(self) -> str:
        return self.llm.model

    def can_resume_without_prompt(self, session_id: str) -> bool:
        loop = self._loops.get(session_id)
        if not loop:
            return False
        return bool(getattr(loop, "_pending_interrupt_tool_calls", {})) or self.interrupts.has_pending(session_id)

    def _touch_session(self, session_id: str):
        self._session_activity[session_id] = time.time()

    async def run(self, session_id: str, req: ChatRequest) -> ChatResponse:
        loop = await self._get_or_create_loop(session_id, req)
        self._touch_session(session_id)
        response = ChatResponse(session_id=session_id, success=False)

        try:
            async for event in loop.run(req.prompt):
                event_type = event["type"]
                if event_type == "done":
                    response.success = True
                    response.content = event.get("content", "")
                    response.error = ""
                elif event_type == "tool_results":
                    response.tool_results.extend(
                        self._serialize_tool_result(result) for result in event.get("results", [])
                    )
                elif event_type == "error":
                    response.error = event.get("message", "")
                elif event_type == "interrupt":
                    response.error = event["interrupt"]["message"]
        except Exception:
            response.error = traceback.format_exc()

        ctx = self._sessions.get(session_id)
        if ctx:
            response.turns = sum(1 for message in loop.messages if message.get("role") == "assistant")
            response.tokens = ctx.total_input_tokens + ctx.total_output_tokens
        return response

    async def run_stream(self, session_id: str, req: ChatRequest) -> AsyncGenerator[dict, None]:
        loop = await self._get_or_create_loop(session_id, req)
        self._touch_session(session_id)

        try:
            async for event in loop.run(req.prompt):
                if event["type"] == "tool_results":
                    event = {
                        **event,
                        "results": [self._serialize_tool_result(result) for result in event.get("results", [])],
                    }
                yield event
        except Exception:
            yield {"type": "error", "message": traceback.format_exc()}

    async def _get_or_create_loop(self, session_id: str, req: ChatRequest):
        if session_id in self._loops:
            loop = self._loops[session_id]
            if req.system_prompt is not None:
                loop.config.system_prompt = req.system_prompt or DEFAULT_SYSTEM_PROMPT
            if req.context:
                loop.ctx.set_business_context(**req.context)
            if req.max_turns is not None:
                loop.config.max_turns = req.max_turns
            return loop

        from agent_loop import AgentLoop, QueryConfig

        ctx = SessionContext(
            session_id=session_id,
            project_root=self._cwd,
            original_cwd=self._cwd,
        )
        if req.context:
            ctx.set_business_context(**req.context)

        config = QueryConfig(
            cwd=self._cwd,
            system_prompt=req.system_prompt or DEFAULT_SYSTEM_PROMPT,
            max_turns=DEFAULT_MAX_TURNS if req.max_turns is None else req.max_turns,
            token_budget=self._token_budget,
            tenant_id=self._tenant_id,
        )

        loop = AgentLoop(
            config=config,
            llm=self.llm,
            tools=self.tools,
            permissions=self.permissions,
            ctx=ctx,
            interrupt_handler=self.interrupts,
            message_store=self.message_store,
            context_enricher=self.context_enricher,
            workflow_bridge=self.workflow_bridge,
            circuit_breaker=self.circuit_breaker,
            monitor=self.monitor,
        )

        if self.message_store:
            loop.messages = await self.message_store.load(session_id)

        self._loops[session_id] = loop
        self._sessions[session_id] = ctx
        return loop

    async def get_session_info(self, session_id: str) -> SessionInfo | None:
        ctx = self._sessions.get(session_id)
        loop = self._loops.get(session_id)
        if not ctx:
            if not self.message_store:
                return None
            messages = await self.message_store.load(session_id)
            if not messages:
                return None
            loop = await self._get_or_create_loop(session_id, ChatRequest(prompt=""))
            if not loop.messages:
                loop.messages = messages
            ctx = self._sessions.get(session_id)
            if not ctx:
                return None
        return SessionInfo(
            session_id=session_id,
            message_count=len(loop.messages) if loop else 0,
            token_usage={
                "input": ctx.total_input_tokens,
                "output": ctx.total_output_tokens,
            },
            has_pending_interrupts=self.interrupts.has_pending(session_id),
        )

    async def delete_session(self, session_id: str):
        loop = self._loops.pop(session_id, None)
        if loop:
            loop.abort()
        self._sessions.pop(session_id, None)
        self._session_activity.pop(session_id, None)
        self.interrupts.clear_session(session_id)
        if self.message_store:
            await self.message_store.delete(session_id)

    async def list_sessions(self, limit: int = 50) -> list[str]:
        if self.message_store:
            session_ids = await self.message_store.list_sessions(limit)
            active_only = sorted(
                (session_id for session_id in self._sessions if session_id not in session_ids),
                key=lambda session_id: self._session_activity.get(session_id, 0.0),
                reverse=True,
            )
            return [*session_ids, *active_only][:limit]

        return sorted(
            self._sessions.keys(),
            key=lambda session_id: self._session_activity.get(session_id, 0.0),
            reverse=True,
        )[:limit]

    def get_pending_interrupts(self, session_id: str = "") -> list[Interrupt]:
        return self.interrupts.get_pending(session_id)

    def resolve_interrupt(self, interrupt_id: str, decision: bool, data: dict | None = None) -> dict:
        return self.interrupts.resume_with_decision(interrupt_id, decision, data)

    @staticmethod
    def _serialize_tool_result(result) -> dict:
        return {
            "tool_name": getattr(result, "tool_name", ""),
            "success": getattr(result, "success", False),
            "data": getattr(result, "data", None),
            "error": getattr(result, "error", None),
            "action_taken": getattr(getattr(result, "action_taken", None), "value", None),
            "interrupt": getattr(result, "interrupt", None),
        }


def create_app(
    llm: LLMClient,
    tools: ToolRegistry,
    permissions: PermissionEngine,
    *,
    cwd: str = "",
    token_budget: int = 200_000,
    tenant_id: str = "",
    **kwargs,
):
    from fastapi import FastAPI
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import FileResponse

    service = AgentService(llm, tools, permissions, cwd=cwd, token_budget=token_budget, tenant_id=tenant_id, **kwargs)
    router = create_router(service)

    app = FastAPI(
        title="WinAgent API",
        description="Agent core service with chat, SSE streaming, interrupts, and metrics.",
        version="1.0.0",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router, prefix="/api/v1")

    @app.get("/monitor")
    async def monitor_panel():
        import os
        html_path = os.path.join(os.path.dirname(__file__), "monitor.html")
        return FileResponse(html_path, media_type="text/html")

    return app

from __future__ import annotations

## 文件职责：REST API 路由定义：chat、interrupt、session 管理等 HTTP 端点

import json
import uuid
from dataclasses import asdict

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from api.schemas import ChatRequest, HealthResponse, InterruptDecision
from observability.metrics import get_collector, get_metrics

EMPTY_PROMPT_DETAIL = "Prompt is required to start a new run"


def create_router(service) -> APIRouter:
    router = APIRouter()

    def _resolve_session_id(req: ChatRequest) -> str:
        requested_session_id = req.session_id or ""
        if req.prompt.strip():
            return requested_session_id or str(uuid.uuid4())
        if requested_session_id and service.can_resume_without_prompt(requested_session_id):
            return requested_session_id
        raise HTTPException(status_code=400, detail=EMPTY_PROMPT_DETAIL)

    @router.get("/health", response_model=dict)
    async def health():
        return asdict(HealthResponse(model=service.model))

    @router.post("/chat", response_model=dict)
    async def chat(req: ChatRequest):
        if req.stream:
            raise HTTPException(status_code=400, detail="Use /api/v1/chat/stream when stream=true.")

        session_id = _resolve_session_id(req)
        try:
            response = await service.run(session_id, req)
            return asdict(response)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @router.post("/chat/stream")
    async def chat_stream(req: ChatRequest):
        session_id = _resolve_session_id(req)

        async def _event_stream():
            try:
                yield (
                    "data: "
                    + json.dumps({"type": "session_started", "session_id": session_id}, ensure_ascii=False)
                    + "\n\n"
                )
                async for event in service.run_stream(session_id, req):
                    yield f"data: {json.dumps(event, ensure_ascii=False, default=str)}\n\n"
                yield "data: [DONE]\n\n"
            except Exception as exc:
                yield f"data: {json.dumps({'type': 'error', 'message': str(exc)}, ensure_ascii=False)}\n\n"

        return StreamingResponse(
            _event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @router.get("/sessions/{session_id}", response_model=dict)
    async def get_session(session_id: str):
        info = await service.get_session_info(session_id)
        if not info:
            raise HTTPException(status_code=404, detail="Session not found")
        return asdict(info)

    @router.delete("/sessions/{session_id}")
    async def delete_session(session_id: str):
        await service.delete_session(session_id)
        return {"deleted": True, "session_id": session_id}

    @router.get("/sessions", response_model=dict)
    async def list_sessions(limit: int = 50):
        sessions = await service.list_sessions(limit)
        return {"sessions": sessions}

    @router.get("/interrupts", response_model=dict)
    async def list_interrupts(session_id: str = ""):
        interrupts = service.get_pending_interrupts(session_id)
        return {"interrupts": [interrupt.to_dict() for interrupt in interrupts]}

    @router.get("/interrupts/{session_id}", response_model=dict)
    async def list_interrupts_by_session(session_id: str):
        interrupts = service.get_pending_interrupts(session_id)
        return {"interrupts": [interrupt.to_dict() for interrupt in interrupts]}

    @router.post("/interrupts/{interrupt_id}/resolve", response_model=dict)
    async def resolve_interrupt(interrupt_id: str, decision: InterruptDecision):
        result = service.resolve_interrupt(interrupt_id, decision.decision, decision.data)
        if not result.get("resolved"):
            raise HTTPException(status_code=404, detail=result.get("error", "Interrupt not found"))
        return result

    @router.get("/metrics", response_model=dict)
    async def metrics():
        return await get_metrics()

    @router.get("/metrics/snapshot", response_model=dict)
    async def metrics_snapshot():
        return await get_collector().get_benchmark_snapshot()

    return router

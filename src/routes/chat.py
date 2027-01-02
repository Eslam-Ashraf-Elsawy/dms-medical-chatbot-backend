from typing import List

from fastapi import APIRouter, HTTPException, Query, Request, status
from fastapi.responses import JSONResponse

from models.enums.ResponseEnums import ResponseSignal
from routes.schemes.chat import (
    ChatMessageItem,
    ChatRequest,
    SessionDetailResponse,
    SessionRenameRequest,
    SessionSummaryItem,
)

chat_router = APIRouter(prefix="/api/v1", tags=["chat", "sessions"])


@chat_router.post("/chat")
async def chat_endpoint(request: Request, body: ChatRequest):
    controller = getattr(request.app.state, "conversation_controller", None)
    if controller is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Conversation controller is not initialized.",
        )

    payload, meta = await controller.process_message(
        message=body.message,
        session_id=body.session_id,
        session_title=body.session_title,
        is_guide_demo=body.is_guide_demo,
        tenant_id=body.tenant_id,
        channel_type=body.channel_type,
    )

    return JSONResponse(
        content=payload,
        headers={
            "X-Session-ID": meta["session_id"],
            "X-Response-Type": meta["response_type"],
            "X-Intent": meta["intent"],
            "X-Language": meta["language"],
            "X-Emergency": "true" if meta.get("is_emergency") else "false",
        },
    )


@chat_router.get("/sessions", response_model=List[SessionSummaryItem])
async def list_sessions_endpoint(
    request: Request,
    tenant_id: str = Query(default="default"),
    channel_type: str = Query(default="web"),
):
    session_model = request.app.state.session_model
    sessions = await session_model.list_sessions(tenant_id=tenant_id, channel_type=channel_type)
    return [
        SessionSummaryItem(
            session_id=s.session_id,
            title=s.title,
            active_language=s.active_language,
            messages_count=s.messages_count,
            total_messages_count=s.total_messages_count,
            summary=s.summary,
            slots=s.slots_json or {},
            updated_at=s.updated_at.isoformat() if s.updated_at else None,
        )
        for s in sessions
    ]


@chat_router.get("/sessions/{session_id}", response_model=SessionDetailResponse)
async def get_session_endpoint(
    request: Request,
    session_id: str,
    tenant_id: str = Query(default="default"),
    channel_type: str = Query(default="web"),
):
    session_model = request.app.state.session_model
    session = await session_model.get_session(
        session_id=session_id, tenant_id=tenant_id, channel_type=channel_type
    )
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=ResponseSignal.SESSION_NOT_FOUND.value,
        )

    messages = await session_model.get_all_messages(session.id)
    return SessionDetailResponse(
        session_id=session.session_id,
        title=session.title,
        active_language=session.active_language,
        messages_count=session.messages_count,
        total_messages_count=session.total_messages_count,
        summary=session.summary,
        slots=session.slots_json or {},
        messages=[
            ChatMessageItem(
                id=m.id,
                role=m.role,
                content=m.content,
                intent=m.intent,
                response_type=m.response_type,
                is_archived=m.is_archived,
                metadata=m.metadata_json or {},
                created_at=m.created_at.isoformat() if m.created_at else None,
            )
            for m in messages
        ],
    )


@chat_router.patch("/sessions/{session_id}", response_model=SessionSummaryItem)
async def rename_session_endpoint(
    request: Request,
    session_id: str,
    body: SessionRenameRequest,
    tenant_id: str = Query(default="default"),
    channel_type: str = Query(default="web"),
):
    session_model = request.app.state.session_model
    updated = await session_model.rename_session(
        session_id=session_id,
        new_title=body.title,
        tenant_id=tenant_id,
        channel_type=channel_type,
    )
    if updated is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=ResponseSignal.SESSION_NOT_FOUND.value,
        )
    return SessionSummaryItem(
        session_id=updated.session_id,
        title=updated.title,
        active_language=updated.active_language,
        messages_count=updated.messages_count,
        total_messages_count=updated.total_messages_count,
        summary=updated.summary,
        slots=updated.slots_json or {},
        updated_at=updated.updated_at.isoformat() if updated.updated_at else None,
    )


@chat_router.delete("/sessions/{session_id}")
async def delete_session_endpoint(
    request: Request,
    session_id: str,
    tenant_id: str = Query(default="default"),
    channel_type: str = Query(default="web"),
):
    session_model = request.app.state.session_model
    deleted = await session_model.delete_session(
        session_id=session_id, tenant_id=tenant_id, channel_type=channel_type
    )
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=ResponseSignal.SESSION_NOT_FOUND.value,
        )
    return {"status": "deleted", "session_id": session_id}

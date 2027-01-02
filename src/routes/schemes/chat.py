from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    session_id: Optional[str] = Field(default=None, max_length=100)
    session_title: Optional[str] = Field(default=None, max_length=120)
    is_guide_demo: bool = Field(default=False)
    tenant_id: str = Field(default="default", max_length=64)
    channel_type: str = Field(default="web", max_length=32)


class SessionRenameRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=120)


class SessionSummaryItem(BaseModel):
    session_id: str
    title: Optional[str] = None
    active_language: str
    messages_count: int
    total_messages_count: int
    summary: Optional[str] = None
    slots: Dict[str, Any] = Field(default_factory=dict)
    updated_at: Optional[str] = None


class ChatMessageItem(BaseModel):
    id: int
    role: str
    content: str
    intent: Optional[str] = None
    response_type: Optional[str] = None
    is_archived: bool = False
    metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: Optional[str] = None


class SessionDetailResponse(BaseModel):
    session_id: str
    title: Optional[str] = None
    active_language: str
    messages_count: int
    total_messages_count: int
    summary: Optional[str] = None
    slots: Dict[str, Any] = Field(default_factory=dict)
    messages: List[ChatMessageItem] = Field(default_factory=list)

from typing import Any, Dict

from pydantic import BaseModel, Field


class VoiceTranscribeResponse(BaseModel):
    """Exact transcription contract aligned with Medical-Chatbot-Task.pdf."""

    text_transcribed: str = Field(..., min_length=1)
    language: str
    language_probability: float
    duration_seconds: float
    model: str
    device: str
    compute_type: str


class VoiceChatResponse(BaseModel):
    """Combined voice transcription + strict text-or-action chat payload."""

    text_transcribed: str = Field(..., min_length=1)
    detected_language: str
    language_probability: float
    duration_seconds: float
    chat_response: Dict[str, Any]

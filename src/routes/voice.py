from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import JSONResponse

from helpers.exceptions import AudioValidationError, SessionConflictError, TranscriptionError
from routes.schemes.voice import VoiceChatResponse, VoiceTranscribeResponse

voice_router = APIRouter(prefix="/api/v1", tags=["voice"])


def _get_voice_controller(request: Request):
    vc = getattr(request.app.state, "voice_controller", None)
    if vc is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Voice controller is not initialized.",
        )
    return vc


@voice_router.post("/voice/transcribe", response_model=VoiceTranscribeResponse)
async def transcribe_voice_endpoint(
    request: Request,
    file: UploadFile = File(...),
    language: Optional[str] = Form(
        default=None,
        description="Optional ISO-639-1 language hint ('ar' or 'en'). Leave empty for auto-detect.",
    ),
):
    """Transcribe an uploaded Arabic/English audio file into text using local faster-whisper."""
    vc = _get_voice_controller(request)
    try:
        result = await vc.transcribe_upload(file=file, language=language)
    except (AudioValidationError, TranscriptionError) as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    return VoiceTranscribeResponse(
        text_transcribed=result.text,
        language=result.language,
        language_probability=result.language_probability,
        duration_seconds=result.duration_seconds,
        model=result.model_id,
        device=result.device,
        compute_type=result.compute_type,
    )


@voice_router.post("/chat/voice", response_model=VoiceChatResponse)
async def chat_voice_endpoint(
    request: Request,
    file: UploadFile = File(...),
    session_id: Optional[str] = Form(default=None),
    tenant_id: str = Form(default="default"),
    channel_type: str = Form(default="web"),
    language: Optional[str] = Form(
        default=None,
        description="Optional ISO-639-1 language hint ('ar' or 'en'). Leave empty for auto-detect.",
    ),
):
    """Transcribe spoken Arabic/English audio and process it end-to-end as a chat turn."""
    vc = _get_voice_controller(request)
    chat_controller = getattr(request.app.state, "conversation_controller", None)
    if chat_controller is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Conversation controller is not initialized.",
        )

    try:
        stt_result = await vc.transcribe_upload(file=file, language=language)
    except (AudioValidationError, TranscriptionError) as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    clean_session_id = (
        None
        if (session_id or "").strip().lower() in ("", "string", "null", "none")
        else session_id.strip()
    )

    try:
        payload, meta = await chat_controller.process_message(
            message=stt_result.text,
            session_id=clean_session_id,
            tenant_id=tenant_id,
            channel_type=channel_type,
        )
    except SessionConflictError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

    body = VoiceChatResponse(
        text_transcribed=stt_result.text,
        detected_language=stt_result.language,
        language_probability=stt_result.language_probability,
        duration_seconds=stt_result.duration_seconds,
        chat_response=payload,
    )
    return JSONResponse(
        content=body.model_dump(),
        headers={
            "X-Session-ID": meta["session_id"],
            "X-Response-Type": meta["response_type"],
            "X-Intent": meta["intent"],
            "X-Language": meta["language"],
            "X-Emergency": "true" if meta.get("is_emergency") else "false",
        },
    )

from enum import Enum


class ResponseSignal(str, Enum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    MEDICAL_ANSWER_SUCCESS = "medical_answer_success"
    ACTION_EXECUTED_SUCCESS = "action_executed_success"
    ACTION_CLARIFICATION_NEEDED = "action_clarification_needed"
    ACTION_NOT_FOUND = "action_not_found"
    VOICE_TRANSCRIBED_SUCCESS = "voice_transcribed_success"
    VOICE_TRANSCRIPTION_ERROR = "voice_transcription_error"
    SESSION_NOT_FOUND = "session_not_found"
    SESSION_CONFLICT = "session_conflict"

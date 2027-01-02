from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import httpx

SUPPORTED_STT_LANG_CODES = {"ar", "en"}

_AUDIO_MIME_MAP = {
    ".wav": "audio/wav",
    ".mp3": "audio/mp3",
    ".webm": "audio/webm",
    ".weba": "audio/webm",
    ".ogg": "audio/ogg",
    ".m4a": "audio/mp4",
    ".mp4": "audio/mp4",
    ".flac": "audio/flac",
    ".aac": "audio/aac",
}
_RETRYABLE_HTTP_STATUSES = {408, 429, 500, 502, 503, 504}


def guess_audio_mime_type(audio_path: str) -> str:
    """Map supported audio extensions (including browser-saved .weba) to canonical MIME types."""
    ext = Path(audio_path).suffix.lower()
    return _AUDIO_MIME_MAP.get(ext, "application/octet-stream")


def is_retryable_httpx_error(exc: BaseException) -> bool:
    """Return True for transient network timeouts or retryable HTTP 429/5xx statuses."""
    if isinstance(exc, (httpx.TimeoutException, httpx.TransportError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError) and exc.response is not None:
        return exc.response.status_code in _RETRYABLE_HTTP_STATUSES
    return False


def normalize_language_hint(language: Optional[str]) -> Optional[str]:
    """
    Normalize optional language hints (e.g. 'ar-EG' -> 'ar').
    Treats auto-detect values and Swagger UI's default 'string' placeholder as None.
    """
    if not language:
        return None
    cleaned = language.strip().lower().split("-", 1)[0].split("_", 1)[0]
    if cleaned in ("auto", "detect", "string", "null", "none", ""):
        return None
    # Whisper audio APIs expect valid 2-letter ISO-639-1 codes (e.g. 'ar', 'en')
    if len(cleaned) != 2 or not cleaned.isalpha():
        return None
    return cleaned


def resolve_detected_language(
    transcript: str,
    raw_language: Optional[str],
    lang_hint: Optional[str] = None,
) -> str:
    """
    Normalize STT language metadata and verify it against the actual transcribed script
    so bilingual initial_prompt biasing never mislabels pure English as 'ar' or vice versa.
    """
    arabic_chars = sum(1 for ch in transcript if "\u0600" <= ch <= "\u06ff")
    latin_chars = sum(1 for ch in transcript if "a" <= ch.lower() <= "z")

    if not lang_hint:
        if arabic_chars > 0 and arabic_chars >= latin_chars:
            return "ar"
        if latin_chars > 0 and arabic_chars == 0:
            return "en"

    cleaned = (raw_language or lang_hint or "").strip().lower()
    if cleaned in ("arabic", "ar"):
        return "ar"
    if cleaned in ("english", "en"):
        return "en"
    if cleaned in SUPPORTED_STT_LANG_CODES:
        return cleaned
    return "ar" if arabic_chars > 0 else "en"


@dataclass(frozen=True)
class TranscriptionResult:
    """Normalized output returned by a Speech-to-Text provider."""

    text: str
    language: str
    language_probability: float
    duration_seconds: float
    model_id: str
    device: str
    compute_type: str


class STTInterface(ABC):
    """Abstract interface for speech-to-text transcription backends."""

    requires_post_correction: bool = True

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if the provider is ready to accept audio."""
        pass

    @abstractmethod
    def transcribe_file(
        self,
        audio_path: str,
        language: Optional[str] = None,
        initial_prompt: Optional[str] = None,
    ) -> TranscriptionResult:
        """Transcribe an audio file on disk into normalized bilingual text."""
        pass

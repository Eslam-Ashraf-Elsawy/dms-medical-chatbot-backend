import logging
from typing import Any, Optional

from openai import BadRequestError, OpenAI
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from stores.llm.providers.OpenAIProvider import _is_retryable_openai_error
from stores.stt.STTInterface import (
    STTInterface,
    TranscriptionResult,
    normalize_language_hint,
    resolve_detected_language,
)

logger = logging.getLogger("dms_medical.stt")


class OpenAIWhisperProvider(STTInterface):
    """
    Cloud Speech-to-Text provider supporting OpenAI Whisper (`whisper-1`, `gpt-4o-mini-transcribe`)
    and OpenAI-compatible audio endpoints such as Groq (`whisper-large-v3-turbo`).
    Requires zero local Whisper weights or VRAM.
    """

    def __init__(
        self,
        api_key: str,
        model_id: str = "whisper-1",
        api_url: Optional[str] = None,
        timeout: float = 30.0,
        max_retries: int = 3,
        initial_prompt: Optional[str] = None,
    ):
        self.api_key = (api_key or "").strip()
        self.api_url = (api_url or "").strip() or None
        self.model_id = (model_id or "whisper-1").strip()
        self.timeout = float(timeout)
        self.max_retries = max(1, int(max_retries))
        self.initial_prompt = (initial_prompt or "").strip() or None

        client_kwargs: dict[str, Any] = {
            "api_key": self.api_key,
            "timeout": self.timeout,
            "max_retries": 0,  # Retry handled explicitly via tenacity
        }
        if self.api_url:
            client_kwargs["base_url"] = self.api_url
        self.client = OpenAI(**client_kwargs)

    def is_available(self) -> bool:
        return bool(self.api_key and self.model_id)

    def _create_transcription_with_retry(self, audio_path: str, **params) -> Any:
        @retry(
            stop=stop_after_attempt(self.max_retries),
            wait=wait_exponential(multiplier=1, min=1, max=8),
            retry=retry_if_exception(_is_retryable_openai_error),
            reraise=True,
        )
        def _run():
            with open(audio_path, "rb") as audio_fp:
                return self.client.audio.transcriptions.create(file=audio_fp, **params)

        return _run()

    def transcribe_file(
        self,
        audio_path: str,
        language: Optional[str] = None,
        initial_prompt: Optional[str] = None,
    ) -> TranscriptionResult:
        lang_hint = normalize_language_hint(language)
        effective_prompt = (initial_prompt or self.initial_prompt or "").strip() or None
        params: dict[str, Any] = {
            "model": self.model_id,
            "response_format": "verbose_json",
        }
        if lang_hint:
            params["language"] = lang_hint
        if effective_prompt:
            params["prompt"] = effective_prompt

        try:
            response = self._create_transcription_with_retry(audio_path, **params)
        except BadRequestError as exc:
            err_text = str(exc).lower()
            if "response_format" in err_text or "verbose_json" in err_text:
                # Models like gpt-4o-mini-transcribe reject verbose_json; fall back to standard json once
                params["response_format"] = "json"
                response = self._create_transcription_with_retry(audio_path, **params)
            else:
                raise

        text = (getattr(response, "text", None) or "").strip()
        detected_lang = resolve_detected_language(
            transcript=text,
            raw_language=getattr(response, "language", None),
            lang_hint=lang_hint,
        )

        duration = round(float(getattr(response, "duration", 0.0) or 0.0), 3)
        return TranscriptionResult(
            text=text,
            language=detected_lang,
            language_probability=1.0,
            duration_seconds=duration,
            model_id=self.model_id,
            device="cloud",
            compute_type="api",
        )

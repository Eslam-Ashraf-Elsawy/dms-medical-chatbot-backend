from pathlib import Path
from typing import List, Optional, Tuple

import httpx
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from stores.stt.STTInterface import (
    STTInterface,
    TranscriptionResult,
    guess_audio_mime_type,
    is_retryable_httpx_error,
    normalize_language_hint,
    resolve_detected_language,
)


def _extract_keyterms(initial_prompt: Optional[str], limit: int = 20) -> List[str]:
    """
    Extract concise domain keyterms (doctors, branches, specialties) from the comma-separated
    glossary prompt while skipping instructional sentences containing colons.
    """
    if not initial_prompt:
        return []
    terms: List[str] = []
    seen: set[str] = set()
    for raw in initial_prompt.split(","):
        cleaned = raw.strip()
        if not cleaned or ":" in cleaned or len(cleaned) < 2 or len(cleaned) > 45:
            continue
        lowered = cleaned.lower()
        if lowered in seen:
            continue
        seen.add(lowered)
        terms.append(cleaned)
        if len(terms) >= limit:
            break
    return terms


class DeepgramSTTProvider(STTInterface):
    """
    Cloud Speech-to-Text provider using Deepgram's `/v1/listen` REST API (`nova-3`).
    Supports regional Arabic locales (`ar-EG`, `ar-SA`, `ar`), bilingual `multi` mode,
    and Nova-3 `keyterm` boosting for hospital entities.
    """

    def __init__(
        self,
        api_key: str,
        model_id: str = "nova-3",
        api_url: str = "https://api.deepgram.com/v1/listen",
        default_language: str = "multi",
        arabic_language: str = "ar-EG",
        timeout: float = 30.0,
        max_retries: int = 3,
        initial_prompt: Optional[str] = None,
    ):
        self.api_key = (api_key or "").strip()
        self.model_id = (model_id or "nova-3").strip()
        self.api_url = (api_url or "https://api.deepgram.com/v1/listen").strip()
        self.default_language = (default_language or "multi").strip()
        self.arabic_language = (arabic_language or "ar-EG").strip()
        self.timeout = float(timeout)
        self.max_retries = max(1, int(max_retries))
        self.initial_prompt = (initial_prompt or "").strip() or None

    def is_available(self) -> bool:
        return bool(self.api_key and self.model_id)

    def _resolve_request_language(self, lang_hint: Optional[str]) -> str:
        if lang_hint == "ar":
            return self.arabic_language or "ar-EG"
        if lang_hint == "en":
            return "en"
        return self.default_language or "multi"

    def _post_audio_with_retry(
        self,
        audio_bytes: bytes,
        mime_type: str,
        query_params: List[Tuple[str, str]],
    ) -> dict:
        headers = {
            "Authorization": f"Token {self.api_key}",
            "Content-Type": mime_type,
        }

        @retry(
            stop=stop_after_attempt(self.max_retries),
            wait=wait_exponential(multiplier=1, min=1, max=8),
            retry=retry_if_exception(is_retryable_httpx_error),
            reraise=True,
        )
        def _run() -> dict:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(
                    self.api_url,
                    params=query_params,
                    headers=headers,
                    content=audio_bytes,
                )
                resp.raise_for_status()
                return resp.json()

        return _run()

    def transcribe_file(
        self,
        audio_path: str,
        language: Optional[str] = None,
        initial_prompt: Optional[str] = None,
    ) -> TranscriptionResult:
        lang_hint = normalize_language_hint(language)
        dg_lang = self._resolve_request_language(lang_hint)
        effective_prompt = (initial_prompt or self.initial_prompt or "").strip() or None

        query_params: List[Tuple[str, str]] = [
            ("model", self.model_id),
            ("language", dg_lang),
            ("smart_format", "true"),
            ("punctuate", "true"),
        ]
        if "nova-3" in self.model_id.lower():
            for term in _extract_keyterms(effective_prompt):
                query_params.append(("keyterm", term))

        audio_bytes = Path(audio_path).read_bytes()
        mime_type = guess_audio_mime_type(audio_path)
        data = self._post_audio_with_retry(audio_bytes, mime_type, query_params)

        results = data.get("results") or {}
        channels = results.get("channels") or []
        first_channel = channels[0] if channels else {}
        alternatives = first_channel.get("alternatives") or []
        best_alt = alternatives[0] if alternatives else {}

        transcript = (best_alt.get("transcript") or "").strip()
        raw_lang = first_channel.get("detected_language")
        detected_lang = resolve_detected_language(
            transcript=transcript,
            raw_language=raw_lang,
            lang_hint=lang_hint,
        )
        confidence = float(best_alt.get("confidence") or 1.0)
        duration = round(float((data.get("metadata") or {}).get("duration") or 0.0), 3)

        return TranscriptionResult(
            text=transcript,
            language=detected_lang,
            language_probability=round(min(max(confidence, 0.0), 1.0), 4),
            duration_seconds=duration,
            model_id=self.model_id,
            device="cloud",
            compute_type="api",
        )

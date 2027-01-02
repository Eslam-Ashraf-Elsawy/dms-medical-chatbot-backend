import base64
from pathlib import Path
from typing import Any, Dict, Optional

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

_MAX_INLINE_BYTES = 14 * 1024 * 1024  # Safe ceiling before base64 expansion hits Gemini's 20 MB limit


class GeminiSTTProvider(STTInterface):
    """
    Cloud Speech-to-Text provider using Google Gemini `generateContent` multimodal audio input.
    Handles Egyptian Arabic, Saudi Arabic, MSA, and English medical terminology natively in one pass.
    """

    requires_post_correction: bool = False

    def __init__(
        self,
        api_key: str,
        model_id: str = "gemini-2.5-flash",
        api_base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout: float = 30.0,
        max_retries: int = 3,
        initial_prompt: Optional[str] = None,
    ):
        self.api_key = (api_key or "").strip()
        self.model_id = (model_id or "gemini-2.5-flash").strip()
        self.api_base_url = (
            api_base_url or "https://generativelanguage.googleapis.com/v1beta"
        ).strip().rstrip("/")
        self.timeout = float(timeout)
        self.max_retries = max(1, int(max_retries))
        self.initial_prompt = (initial_prompt or "").strip() or None

    def is_available(self) -> bool:
        return bool(self.api_key and self.model_id)

    def _generate_with_retry(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        url = f"{self.api_base_url}/models/{self.model_id}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }

        @retry(
            stop=stop_after_attempt(self.max_retries),
            wait=wait_exponential(multiplier=1, min=1, max=8),
            retry=retry_if_exception(is_retryable_httpx_error),
            reraise=True,
        )
        def _run() -> Dict[str, Any]:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                return resp.json()

        return _run()

    def transcribe_file(
        self,
        audio_path: str,
        language: Optional[str] = None,
        initial_prompt: Optional[str] = None,
    ) -> TranscriptionResult:
        audio_bytes = Path(audio_path).read_bytes()
        if len(audio_bytes) > _MAX_INLINE_BYTES:
            raise ValueError(
                "Audio file exceeds Gemini inline transcription ceiling (~14 MB raw). "
                "Please trim the recording or use Deepgram/Whisper for long audio."
            )

        lang_hint = normalize_language_hint(language)
        effective_glossary = (initial_prompt or self.initial_prompt or "").strip()
        hint_line = ""
        if lang_hint == "ar":
            hint_line = "Language hint: Arabic (likely Egyptian or Saudi dialect).\n"
        elif lang_hint == "en":
            hint_line = "Language hint: English.\n"

        system_instruction = (
            "You are a strict verbatim Speech-to-Text (ASR) engine for a bilingual Egyptian/Saudi "
            "Arabic and English medical portal.\n"
            "RULES:\n"
            "- Transcribe ONLY what is spoken verbatim in its exact original language/dialect.\n"
            "- Preserve natural spoken dialect words (such as عايز، إيه، مش، عندي، أبغى، إيش) as spoken; "
            "NEVER translate or rewrite colloquial speech into formal Arabic or English.\n"
            "- Match hospital, branch, doctor, and medical specialty names accurately using the glossary below when heard.\n"
            "- Output ONLY the transcribed words with NO quotes, NO prefixes, NO commentary, and NEVER answer questions."
        )
        prompt_text = (
            f"{hint_line}"
            + (f"Hospital & Medical Glossary: {effective_glossary}\n" if effective_glossary else "")
            + "Transcribe the attached audio accurately."
        )

        payload: Dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_instruction}]},
            "contents": [
                {
                    "parts": [
                        {"text": prompt_text},
                        {
                            "inline_data": {
                                "mime_type": guess_audio_mime_type(audio_path),
                                "data": base64.b64encode(audio_bytes).decode("ascii"),
                            }
                        },
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.0,
                "maxOutputTokens": 512,
            },
        }

        data = self._generate_with_retry(payload)
        candidates = data.get("candidates") or []
        parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
        transcript = " ".join(
            str(p.get("text") or "").strip() for p in parts if p.get("text")
        ).strip()
        transcript = transcript.strip('"').strip("'").strip()

        detected_lang = resolve_detected_language(
            transcript=transcript,
            raw_language=None,
            lang_hint=lang_hint,
        )
        return TranscriptionResult(
            text=transcript,
            language=detected_lang,
            language_probability=1.0,
            duration_seconds=0.0,
            model_id=self.model_id,
            device="cloud",
            compute_type="api",
        )

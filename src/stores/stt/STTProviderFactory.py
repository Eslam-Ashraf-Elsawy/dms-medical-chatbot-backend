import logging
from typing import Optional

from helpers.compute import ResolvedComputeProfile
from helpers.config import Settings
from stores.stt.providers.DeepgramSTTProvider import DeepgramSTTProvider
from stores.stt.providers.FasterWhisperProvider import FasterWhisperProvider
from stores.stt.providers.GeminiSTTProvider import GeminiSTTProvider
from stores.stt.providers.OpenAIWhisperProvider import OpenAIWhisperProvider
from stores.stt.STTInterface import STTInterface

logger = logging.getLogger("dms_medical.stt")

_GROQ_OPENAI_BASE_URL = "https://api.groq.com/openai/v1"
_GROQ_DEFAULT_WHISPER_MODEL = "whisper-large-v3"


class STTProviderFactory:
    """Factory creating configured Speech-to-Text providers (local faster-whisper or cloud OpenAI/Groq)."""

    def __init__(self, settings: Settings, compute_profile: Optional[ResolvedComputeProfile] = None):
        self.settings = settings
        self.compute_profile = compute_profile

    def _create_local(self) -> Optional[STTInterface]:
        if not FasterWhisperProvider.is_package_installed():
            logger.warning(
                "faster-whisper package is not installed; local voice transcription is unavailable."
            )
            return None

        whisper_device = (self.settings.WHISPER_DEVICE or "auto").strip().lower()
        if whisper_device == "auto" and self.compute_profile is not None:
            whisper_device = self.compute_profile.active_device

        model_id = (
            self.compute_profile.whisper_model_id
            if self.compute_profile is not None
            else (self.settings.WHISPER_MODEL_ID or self.settings.WHISPER_MODEL_CPU)
        )
        compute_type = (
            self.compute_profile.whisper_compute_type
            if self.compute_profile is not None
            else ("float16" if whisper_device == "cuda" else "int8")
        )
        cpu_fallback_model = (
            (self.settings.WHISPER_MODEL_ID or "").strip() or self.settings.WHISPER_MODEL_CPU
        )

        return FasterWhisperProvider(
            model_id=model_id,
            device=whisper_device,
            compute_type=compute_type,
            cache_dir=self.settings.MODEL_CACHE_DIR,
            beam_size=self.settings.WHISPER_BEAM_SIZE,
            vad_filter=self.settings.WHISPER_VAD_FILTER,
            initial_prompt=self.settings.WHISPER_INITIAL_PROMPT,
            cpu_fallback_model_id=cpu_fallback_model,
        )

    def create(self, backend: Optional[str] = None) -> Optional[STTInterface]:
        normalized = (backend or self.settings.STT_BACKEND or "LOCAL").strip().upper()

        if normalized in ("LOCAL", "FASTER_WHISPER", "WHISPER"):
            return self._create_local()

        if normalized in ("OPENAI", "GROQ", "OPENAI_COMPATIBLE"):
            api_key = (self.settings.OPENAI_STT_API_KEY or self.settings.OPENAI_API_KEY or "").strip()
            api_url = (self.settings.OPENAI_STT_API_URL or "").strip() or (
                _GROQ_OPENAI_BASE_URL if normalized == "GROQ" else None
            )
            model_id = (self.settings.OPENAI_STT_MODEL_ID or "").strip() or (
                _GROQ_DEFAULT_WHISPER_MODEL if normalized == "GROQ" else "whisper-1"
            )
            if normalized == "GROQ" and model_id == "whisper-1":
                model_id = _GROQ_DEFAULT_WHISPER_MODEL

            if not api_key:
                msg = f"STT_BACKEND='{normalized}' selected, missing OPENAI_STT_API_KEY (or OPENAI_API_KEY)"
                if self.settings.ALLOW_LOCAL_FALLBACK:
                    logger.error("[STTConfig] %s. Falling back cleanly to LOCAL faster-whisper.", msg)
                    return self._create_local()
                raise ValueError(f"[STTConfig] {msg}")

            return OpenAIWhisperProvider(
                api_key=api_key,
                model_id=model_id,
                api_url=api_url,
                timeout=self.settings.STT_TIMEOUT_SECONDS,
                max_retries=self.settings.MAX_PROVIDER_RETRIES,
                initial_prompt=self.settings.WHISPER_INITIAL_PROMPT,
            )

        if normalized == "DEEPGRAM":
            api_key = (self.settings.DEEPGRAM_API_KEY or "").strip()
            if not api_key:
                msg = "STT_BACKEND='DEEPGRAM' selected, missing DEEPGRAM_API_KEY"
                if self.settings.ALLOW_LOCAL_FALLBACK:
                    logger.error("[STTConfig] %s. Falling back cleanly to LOCAL faster-whisper.", msg)
                    return self._create_local()
                raise ValueError(f"[STTConfig] {msg}")

            return DeepgramSTTProvider(
                api_key=api_key,
                model_id=self.settings.DEEPGRAM_MODEL_ID,
                api_url=self.settings.DEEPGRAM_API_URL,
                default_language=self.settings.DEEPGRAM_LANGUAGE,
                arabic_language=self.settings.DEEPGRAM_ARABIC_LANGUAGE,
                timeout=self.settings.STT_TIMEOUT_SECONDS,
                max_retries=self.settings.MAX_PROVIDER_RETRIES,
                initial_prompt=self.settings.WHISPER_INITIAL_PROMPT,
            )

        if normalized in ("GEMINI", "GOOGLE"):
            api_key = (self.settings.GEMINI_API_KEY or "").strip()
            if not api_key:
                msg = f"STT_BACKEND='{normalized}' selected, missing GEMINI_API_KEY"
                if self.settings.ALLOW_LOCAL_FALLBACK:
                    logger.error("[STTConfig] %s. Falling back cleanly to LOCAL faster-whisper.", msg)
                    return self._create_local()
                raise ValueError(f"[STTConfig] {msg}")

            return GeminiSTTProvider(
                api_key=api_key,
                model_id=self.settings.GEMINI_STT_MODEL_ID,
                api_base_url=self.settings.GEMINI_API_BASE_URL,
                timeout=self.settings.STT_TIMEOUT_SECONDS,
                max_retries=self.settings.MAX_PROVIDER_RETRIES,
                initial_prompt=self.settings.WHISPER_INITIAL_PROMPT,
            )

        raise ValueError(f"Unsupported STT backend: {backend}")

import asyncio
import logging
import math
import os
import tempfile
from pathlib import Path
from typing import List, Optional

from fastapi import UploadFile

from controllers.BaseController import BaseController
from helpers.entity_matcher import DirectorySnapshot
from helpers.exceptions import AudioValidationError, TranscriptionError
from helpers.middleware import get_request_id
from stores.stt.STTInterface import STTInterface, TranscriptionResult

logger = logging.getLogger("dms_medical.voice")

_CHUNK_BYTES = 64 * 1024  # 64 KB streaming validation buffer
_MAX_WHISPER_PROMPT_TOKEN_BUDGET = 200  # Stay safely below Groq/OpenAI 224-token prompt ceiling


def _estimate_whisper_tokens(text: str) -> int:
    """Conservative GPT-2 BPE token estimate (Arabic UTF-8 chars consume ~1-1.2 tokens each)."""
    score = 0.0
    for ch in text:
        if ch.isspace():
            score += 0.25
        elif ch.isascii():
            score += 0.35
        else:
            score += 1.2
    return math.ceil(score)


def build_domain_stt_prompt(
    snapshot: Optional[DirectorySnapshot],
    extra_prompt: Optional[str] = None,
    max_chars: int = 500,
) -> Optional[str]:
    """
    Build a concise bilingual Whisper prompt from live DB directory entities (hospital,
    branches, specializations, and doctors) with zero hardcoded names.
    """
    if max_chars <= 0:
        return (extra_prompt or "").strip() or None

    candidates: List[str] = []
    if extra_prompt and extra_prompt.strip():
        candidates.append(extra_prompt.strip())

    if snapshot is not None:
        if snapshot.hospital is not None:
            for val in (snapshot.hospital.name_en, snapshot.hospital.name_ar):
                if val and val.strip():
                    candidates.append(val.strip())

        for branch in snapshot.branches:
            for val in (branch.city_en, branch.city_ar, branch.name_en, branch.name_ar):
                if val and val.strip():
                    candidates.append(val.strip())

        for spec in snapshot.specializations:
            for val in (spec.name_en, spec.name_ar):
                if val and val.strip():
                    candidates.append(val.strip())

        for doc in snapshot.doctors:
            for val in (doc.name_en, doc.name_ar):
                if val and val.strip():
                    candidates.append(val.strip())

    seen_lower: set[str] = set()
    chosen: List[str] = []
    for raw in candidates:
        key = raw.lower()
        if key in seen_lower:
            continue
        seen_lower.add(key)

        trial = ", ".join([*chosen, raw])
        if (
            len(trial) <= max_chars
            and _estimate_whisper_tokens(trial) <= _MAX_WHISPER_PROMPT_TOKEN_BUDGET
        ):
            chosen.append(raw)

    return ", ".join(chosen).strip() or None


class VoiceController(BaseController):
    """
    Validates uploaded audio payloads (format, size, emptiness) and runs Speech-to-Text
    off the asyncio event loop without retaining temporary audio files on disk.
    """

    def __init__(
        self,
        stt_client: Optional[STTInterface],
        domain_prompt: Optional[str] = None,
    ):
        super().__init__()
        self.stt_client = stt_client
        self.domain_prompt = (domain_prompt or "").strip() or None

    def validate_audio_filename(self, filename: Optional[str]) -> str:
        safe_name = os.path.basename((filename or "").strip())
        if not safe_name:
            raise AudioValidationError("Audio filename is missing.", status_code=400)
        ext = Path(safe_name).suffix.lower()
        allowed = self.app_settings.allowed_audio_extensions_set
        if not ext or ext not in allowed:
            raise AudioValidationError(
                f"Unsupported audio format '{ext or 'unknown'}'. "
                f"Allowed formats: {', '.join(sorted(allowed))}.",
                status_code=400,
            )
        return ext

    async def transcribe_upload(
        self,
        file: UploadFile,
        language: Optional[str] = None,
    ) -> TranscriptionResult:
        if self.stt_client is None or not self.stt_client.is_available():
            raise TranscriptionError(
                "Speech-to-text service is not available. Ensure faster-whisper is installed.",
                status_code=503,
            )

        ext = self.validate_audio_filename(file.filename)
        max_bytes = max(1, int(self.app_settings.MAX_AUDIO_SIZE_MB)) * 1024 * 1024

        with tempfile.TemporaryDirectory(prefix="dms_voice_") as tmp_dir:
            temp_audio_path = os.path.join(tmp_dir, f"input{ext}")
            total_bytes = 0

            with open(temp_audio_path, "wb") as out_fp:
                while True:
                    chunk = await file.read(_CHUNK_BYTES)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > max_bytes:
                        raise AudioValidationError(
                            f"Audio file exceeds maximum allowed size of "
                            f"{self.app_settings.MAX_AUDIO_SIZE_MB} MB.",
                            status_code=413,
                        )
                    out_fp.write(chunk)

            if total_bytes == 0:
                raise AudioValidationError("Uploaded audio file is empty.", status_code=400)

            try:
                if self.domain_prompt:
                    result = await asyncio.to_thread(
                        self.stt_client.transcribe_file,
                        temp_audio_path,
                        language,
                        initial_prompt=self.domain_prompt,
                    )
                else:
                    result = await asyncio.to_thread(
                        self.stt_client.transcribe_file,
                        temp_audio_path,
                        language,
                    )
            except Exception as exc:
                logger.exception(
                    "Voice transcription failed [request_id=%s]: %s",
                    get_request_id(),
                    exc,
                )
                raise TranscriptionError(
                    f"Failed to transcribe audio file: {exc}",
                    status_code=422,
                ) from exc

        if not result.text or not result.text.strip():
            raise TranscriptionError(
                "No recognizable speech was detected in the uploaded audio.",
                status_code=422,
            )

        return result

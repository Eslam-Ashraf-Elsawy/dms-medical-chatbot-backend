import ctypes
import importlib.util
import logging
import os
import sys
import threading
from pathlib import Path
from typing import Any, Optional

from stores.stt.STTInterface import (
    STTInterface,
    TranscriptionResult,
    normalize_language_hint,
    resolve_detected_language,
)

logger = logging.getLogger("dms_medical.stt")


def _register_windows_nvidia_dll_dirs() -> None:
    """Add pip-installed NVIDIA cuBLAS/cuDNN DLL folders on Windows if present in site-packages."""
    if os.name != "nt":
        return
    for entry in list(sys.path):
        nvidia_root = Path(entry) / "nvidia"
        if not nvidia_root.is_dir():
            continue
        for sub in ("cublas", "cudnn", "cuda_runtime"):
            bin_dir = nvidia_root / sub / "bin"
            if bin_dir.is_dir():
                bin_str = str(bin_dir)
                if hasattr(os, "add_dll_directory"):
                    try:
                        os.add_dll_directory(bin_str)
                    except OSError:
                        pass
                if bin_str not in os.environ.get("PATH", ""):
                    os.environ["PATH"] = f"{bin_str};{os.environ.get('PATH', '')}"


def _can_ctranslate2_use_cuda() -> bool:
    """Verify both a CUDA device and required cuBLAS/cuDNN shared libs are loadable before GPU load."""
    _register_windows_nvidia_dll_dirs()
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() <= 0:
            return False
    except Exception:
        return False

    if os.name == "nt":
        for dll_name in ("cublas64_12.dll", "cudnn64_9.dll"):
            try:
                ctypes.WinDLL(dll_name)
            except OSError:
                return False
    return True


class FasterWhisperProvider(STTInterface):
    """
    Offline Speech-to-Text provider powered by faster-whisper (CTranslate2).
    Supports GPU (float16) and CPU (int8) with automatic CUDA-to-CPU resilience
    when cuDNN/cuBLAS libraries are absent or GPU memory is constrained.
    """

    def __init__(
        self,
        model_id: str = "small",
        device: str = "auto",
        compute_type: Optional[str] = None,
        cache_dir: Optional[str] = None,
        beam_size: int = 5,
        vad_filter: bool = True,
        initial_prompt: Optional[str] = None,
        cpu_fallback_model_id: Optional[str] = None,
    ):
        self.model_id = (model_id or "small").strip()
        self.cpu_fallback_model_id = (cpu_fallback_model_id or self.model_id).strip()
        self.requested_device = (device or "auto").strip().lower()
        self.requested_compute_type = compute_type
        self.download_root = (
            os.path.join(os.path.abspath(cache_dir.strip()), "whisper")
            if cache_dir and cache_dir.strip()
            else None
        )
        self.beam_size = max(1, int(beam_size))
        self.vad_filter = bool(vad_filter)
        self.initial_prompt = (initial_prompt or "").strip() or None

        self._lock = threading.Lock()
        self._model: Optional[Any] = None
        self._active_device: str = "cpu"
        self._active_compute_type: str = "int8"
        self._active_model_id: str = self.model_id

    @staticmethod
    def is_package_installed() -> bool:
        return importlib.util.find_spec("faster_whisper") is not None

    def is_available(self) -> bool:
        return self.is_package_installed()

    def _resolve_target_runtime(self) -> tuple[str, str, str]:
        if self.requested_device == "cpu":
            return self.cpu_fallback_model_id, "cpu", "int8"

        if self.requested_device in ("auto", "cuda"):
            if _can_ctranslate2_use_cuda():
                return (
                    self.model_id,
                    "cuda",
                    self.requested_compute_type or "float16",
                )
            logger.warning(
                "[WhisperSTT] CUDA requested/auto ('%s'), but CTranslate2 cuBLAS/cuDNN runtime "
                "is unavailable; running offline Whisper model '%s' on CPU (int8).",
                self.model_id,
                self.cpu_fallback_model_id,
            )
        return self.cpu_fallback_model_id, "cpu", "int8"

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model

        with self._lock:
            if self._model is not None:
                return self._model

            from faster_whisper import WhisperModel

            if self.download_root:
                os.makedirs(self.download_root, exist_ok=True)

            target_model, target_device, target_compute = self._resolve_target_runtime()
            try:
                self._model = WhisperModel(
                    target_model,
                    device=target_device,
                    compute_type=target_compute,
                    download_root=self.download_root,
                )
                self._active_model_id = target_model
                self._active_device = target_device
                self._active_compute_type = target_compute
            except Exception as exc:
                if target_device != "cpu":
                    logger.warning(
                        "[WhisperSTT] Failed initializing CUDA model '%s' (%s); falling back to CPU '%s' (int8).",
                        target_model,
                        exc,
                        self.cpu_fallback_model_id,
                    )
                    self._model = WhisperModel(
                        self.cpu_fallback_model_id,
                        device="cpu",
                        compute_type="int8",
                        download_root=self.download_root,
                    )
                    self._active_model_id = self.cpu_fallback_model_id
                    self._active_device = "cpu"
                    self._active_compute_type = "int8"
                else:
                    raise

            logger.info(
                "Loaded faster-whisper model '%s' on device=%s compute_type=%s cache=%s",
                self._active_model_id,
                self._active_device,
                self._active_compute_type,
                self.download_root or "default",
            )
            return self._model

    def transcribe_file(
        self,
        audio_path: str,
        language: Optional[str] = None,
        initial_prompt: Optional[str] = None,
    ) -> TranscriptionResult:
        model = self._load_model()
        lang_hint = normalize_language_hint(language)
        effective_prompt = (initial_prompt or self.initial_prompt or "").strip() or None

        kwargs: dict[str, Any] = {
            "beam_size": self.beam_size,
            "vad_filter": self.vad_filter,
        }
        if lang_hint:
            kwargs["language"] = lang_hint
        if effective_prompt:
            kwargs["initial_prompt"] = effective_prompt

        try:
            segments, info = model.transcribe(audio_path, **kwargs)
            text_parts = [seg.text.strip() for seg in segments if getattr(seg, "text", "").strip()]
        except RuntimeError as exc:
            # Handle late CUDA/cuDNN failure raised on first tensor execution (not constructor)
            if self._active_device != "cpu":
                logger.warning(
                    "[WhisperSTT] Runtime CUDA transcription error (%s); reloading on CPU (int8).",
                    exc,
                )
                with self._lock:
                    self._model = None
                    self.requested_device = "cpu"
                model = self._load_model()
                segments, info = model.transcribe(audio_path, **kwargs)
                text_parts = [
                    seg.text.strip() for seg in segments if getattr(seg, "text", "").strip()
                ]
            else:
                raise

        transcript = " ".join(text_parts).strip()
        detected_lang = resolve_detected_language(
            transcript=transcript,
            raw_language=getattr(info, "language", None),
            lang_hint=lang_hint,
        )

        return TranscriptionResult(
            text=transcript,
            language=detected_lang,
            language_probability=round(float(getattr(info, "language_probability", 0.0) or 0.0), 4),
            duration_seconds=round(float(getattr(info, "duration", 0.0) or 0.0), 3),
            model_id=self._active_model_id,
            device=self._active_device,
            compute_type=self._active_compute_type,
        )

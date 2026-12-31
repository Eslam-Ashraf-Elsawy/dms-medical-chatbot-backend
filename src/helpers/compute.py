import logging
import shutil
import subprocess
from dataclasses import dataclass

from helpers.config import Settings

logger = logging.getLogger("dms_medical.compute")


@dataclass(frozen=True)
class ResolvedComputeProfile:
    """Unified runtime compute profile propagated to LLM, Embeddings, and Whisper STT."""

    requested_mode: str
    active_device: str  # "cpu" or "cuda"
    cuda_available: bool
    whisper_compute_type: str  # "int8" for CPU, "float16" for CUDA
    whisper_model_id: str
    generation_model_id: str
    embedding_device: str


def _detect_cuda_available() -> bool:
    """Safely probes CUDA availability without requiring heavy GPU libs to be installed."""
    try:
        import ctranslate2
        if ctranslate2.get_cuda_device_count() > 0:
            return True
    except Exception:
        pass

    try:
        import torch
        if torch.cuda.is_available():
            return True
    except Exception:
        pass

    nvsmi = shutil.which("nvidia-smi")
    if nvsmi:
        try:
            proc = subprocess.run(
                [nvsmi, "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return True
        except Exception:
            pass

    return False


def resolve_compute_profile(settings: Settings) -> ResolvedComputeProfile:
    """
    Resolves COMPUTE_MODE ('auto' | 'cpu' | 'gpu') into consistent settings across
    LLM generation, local embeddings, and faster-whisper transcription.
    """
    mode = (settings.COMPUTE_MODE or "auto").strip().lower()
    cuda_available = _detect_cuda_available()

    if mode == "cpu":
        active_device = "cpu"
    elif mode == "gpu":
        if cuda_available:
            active_device = "cuda"
        else:
            logger.warning(
                "[ComputeResolver] COMPUTE_MODE='gpu' requested, but CUDA is unavailable. "
                "Falling back cleanly to CPU mode."
            )
            active_device = "cpu"
    else:
        active_device = "cuda" if cuda_available else "cpu"

    is_gpu = active_device == "cuda"

    whisper_compute_type = "float16" if is_gpu else "int8"
    whisper_model_id = (
        settings.WHISPER_MODEL_ID.strip()
        if settings.WHISPER_MODEL_ID and settings.WHISPER_MODEL_ID.strip()
        else (settings.WHISPER_MODEL_GPU if is_gpu else settings.WHISPER_MODEL_CPU)
    )

    generation_model_id = (
        settings.GENERATION_MODEL_ID.strip()
        if settings.GENERATION_MODEL_ID and settings.GENERATION_MODEL_ID.strip()
        else (settings.GENERATION_MODEL_GPU if is_gpu else settings.GENERATION_MODEL_CPU)
    )

    return ResolvedComputeProfile(
        requested_mode=mode,
        active_device=active_device,
        cuda_available=cuda_available,
        whisper_compute_type=whisper_compute_type,
        whisper_model_id=whisper_model_id,
        generation_model_id=generation_model_id,
        embedding_device=active_device,
    )

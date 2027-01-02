import logging
import shutil
import subprocess
from dataclasses import dataclass
from typing import Optional, Tuple

from helpers.config import Settings
from stores.llm.providers.LocalFastEmbedProvider import infer_embedding_size

logger = logging.getLogger("dms_medical.compute")


@dataclass(frozen=True)
class ResolvedComputeProfile:
    """Unified runtime compute profile propagated to LLM, Embeddings, and Whisper STT."""

    requested_mode: str
    active_device: str  # "cpu" or "cuda"
    cuda_available: bool
    whisper_compute_type: str  # "int8" for CPU, "float16" for CUDA
    whisper_model_id: str
    requested_generation_backend: str
    effective_generation_backend: str
    generation_model_id: str
    generation_fallback_reason: Optional[str]
    embedding_device: str
    requested_embedding_backend: str = "LOCAL"
    effective_embedding_backend: str = "LOCAL_FASTEMBED"
    embedding_model_id: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    embedding_model_size: int = 384
    embedding_fallback_reason: Optional[str] = None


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


def _normalize_generation_backend(backend: Optional[str]) -> str:
    raw = (backend or "LOCAL").strip().upper()
    if raw in ("OLLAMA", "LOCAL_OLLAMA", "LOCAL_LLM", "LMSTUDIO", "VLLM"):
        return "LOCAL"
    return raw


def _resolve_local_model(settings: Settings, is_gpu: bool) -> str:
    explicit = (settings.LOCAL_MODEL_ID or "").strip()
    if explicit:
        return explicit
    return settings.LOCAL_MODEL_GPU if is_gpu else settings.LOCAL_MODEL_CPU


def _resolve_generation_target(
    settings: Settings, is_gpu: bool
) -> Tuple[str, str, str, Optional[str]]:
    """
    Validates the requested generation provider's dedicated settings and selects its model.
    If required credentials/model are missing, logs an explicit ERROR and (when
    ALLOW_LOCAL_FALLBACK=True) falls back cleanly to Local LLM instead of crashing
    or sending the wrong provider's model ID.
    """
    requested = _normalize_generation_backend(settings.GENERATION_BACKEND)
    local_model = _resolve_local_model(settings, is_gpu)

    missing_reason: Optional[str] = None
    selected_model: Optional[str] = None

    if requested == "LOCAL":
        if not (settings.LOCAL_API_URL or "").strip():
            missing_reason = "LOCAL_API_URL is empty"
        else:
            selected_model = local_model
    elif requested == "OPENROUTER":
        missing = []
        if not (settings.OPENROUTER_API_KEY or "").strip():
            missing.append("OPENROUTER_API_KEY")
        if not (settings.OPENROUTER_API_URL or "").strip():
            missing.append("OPENROUTER_API_URL")
        if not (settings.OPENROUTER_MODEL_ID or "").strip():
            missing.append("OPENROUTER_MODEL_ID")
        if missing:
            missing_reason = f"OPENROUTER selected, missing: {', '.join(missing)}"
        else:
            selected_model = settings.OPENROUTER_MODEL_ID.strip()
    elif requested == "OPENAI":
        missing = []
        if not (settings.OPENAI_API_KEY or "").strip():
            missing.append("OPENAI_API_KEY")
        if not (settings.OPENAI_MODEL_ID or "").strip():
            missing.append("OPENAI_MODEL_ID")
        if missing:
            missing_reason = f"OPENAI selected, missing: {', '.join(missing)}"
        else:
            selected_model = settings.OPENAI_MODEL_ID.strip()
    elif requested == "COHERE":
        missing = []
        if not (settings.COHERE_API_KEY or "").strip():
            missing.append("COHERE_API_KEY")
        if not (settings.COHERE_MODEL_ID or "").strip():
            missing.append("COHERE_MODEL_ID")
        if missing:
            missing_reason = f"COHERE selected, missing: {', '.join(missing)}"
        else:
            selected_model = settings.COHERE_MODEL_ID.strip()
    elif requested == "AZURE":
        missing = []
        if not (settings.AZURE_OPENAI_ENDPOINT or "").strip():
            missing.append("AZURE_OPENAI_ENDPOINT")
        if (settings.AZURE_AUTH_MODE or "api_key").strip().lower() == "api_key" and not (
            settings.AZURE_OPENAI_API_KEY or ""
        ).strip():
            missing.append("AZURE_OPENAI_API_KEY")
        if not (settings.AZURE_MODEL_ID or "").strip():
            missing.append("AZURE_MODEL_ID")
        if missing:
            missing_reason = f"AZURE selected, missing: {', '.join(missing)}"
        else:
            selected_model = settings.AZURE_MODEL_ID.strip()
    elif requested == "GEMINI":
        missing = []
        if not (settings.GEMINI_API_KEY or "").strip():
            missing.append("GEMINI_API_KEY")
        if not (settings.GEMINI_MODEL_ID or "").strip():
            missing.append("GEMINI_MODEL_ID")
        if missing:
            missing_reason = f"GEMINI selected, missing: {', '.join(missing)}"
        else:
            selected_model = settings.GEMINI_MODEL_ID.strip()
    else:
        missing_reason = f"Unknown GENERATION_BACKEND='{requested}'"

    if missing_reason:
        if settings.ALLOW_LOCAL_FALLBACK and requested != "LOCAL":
            logger.error(
                "[LLMConfig] %s. Falling back to default LOCAL provider (model='%s').",
                missing_reason,
                local_model,
            )
            return requested, "LOCAL", local_model, missing_reason
        raise ValueError(f"[LLMConfig] {missing_reason}")

    return requested, requested, selected_model or local_model, None


def _normalize_embedding_backend(backend: Optional[str]) -> str:
    raw = (backend or "LOCAL").strip().upper()
    if raw in ("LOCAL", "LOCAL_FASTEMBED", "FASTEMBED"):
        return "LOCAL_FASTEMBED"
    return raw


def _resolve_embedding_target(
    settings: Settings,
) -> Tuple[str, str, str, int, Optional[str]]:
    """Resolves active embedding backend, model ID, vector dimension, and fallback if misconfigured."""
    requested = _normalize_embedding_backend(settings.EMBEDDING_BACKEND)
    local_model = (settings.LOCAL_EMBEDDING_MODEL_ID or "").strip() or (
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    override_model = (settings.EMBEDDING_MODEL_ID or "").strip() or None
    override_size = settings.EMBEDDING_MODEL_SIZE

    missing_reason: Optional[str] = None
    selected_model: Optional[str] = None

    if requested == "LOCAL_FASTEMBED":
        selected_model = override_model or local_model
    elif requested == "OPENROUTER":
        model = override_model or (settings.OPENROUTER_EMBEDDING_MODEL_ID or "").strip()
        missing = []
        if not (settings.OPENROUTER_API_KEY or "").strip():
            missing.append("OPENROUTER_API_KEY")
        if not (settings.OPENROUTER_API_URL or "").strip():
            missing.append("OPENROUTER_API_URL")
        if not model:
            missing.append("OPENROUTER_EMBEDDING_MODEL_ID")
        if missing:
            missing_reason = f"OPENROUTER embeddings selected, missing: {', '.join(missing)}"
        else:
            selected_model = model
    elif requested == "OPENAI":
        model = override_model or (settings.OPENAI_EMBEDDING_MODEL_ID or "").strip()
        missing = []
        if not (settings.OPENAI_API_KEY or "").strip():
            missing.append("OPENAI_API_KEY")
        if not model:
            missing.append("OPENAI_EMBEDDING_MODEL_ID")
        if missing:
            missing_reason = f"OPENAI embeddings selected, missing: {', '.join(missing)}"
        else:
            selected_model = model
    elif requested == "COHERE":
        model = override_model or (settings.COHERE_EMBEDDING_MODEL_ID or "").strip()
        missing = []
        if not (settings.COHERE_API_KEY or "").strip():
            missing.append("COHERE_API_KEY")
        if not model:
            missing.append("COHERE_EMBEDDING_MODEL_ID")
        if missing:
            missing_reason = f"COHERE embeddings selected, missing: {', '.join(missing)}"
        else:
            selected_model = model
    elif requested == "AZURE":
        model = override_model or (settings.AZURE_EMBEDDING_MODEL_ID or "").strip()
        missing = []
        if not (settings.AZURE_OPENAI_ENDPOINT or "").strip():
            missing.append("AZURE_OPENAI_ENDPOINT")
        if (settings.AZURE_AUTH_MODE or "api_key").strip().lower() == "api_key" and not (
            settings.AZURE_OPENAI_API_KEY or ""
        ).strip():
            missing.append("AZURE_OPENAI_API_KEY")
        if not model:
            missing.append("AZURE_EMBEDDING_MODEL_ID")
        if missing:
            missing_reason = f"AZURE embeddings selected, missing: {', '.join(missing)}"
        else:
            selected_model = model
    else:
        missing_reason = f"Unknown EMBEDDING_BACKEND='{requested}'"

    if missing_reason:
        if settings.ALLOW_LOCAL_FALLBACK and requested != "LOCAL_FASTEMBED":
            logger.error(
                "[EmbedConfig] %s. Falling back to LOCAL_FASTEMBED (model='%s').",
                missing_reason,
                local_model,
            )
            return (
                requested,
                "LOCAL_FASTEMBED",
                local_model,
                infer_embedding_size(local_model, 384),
                missing_reason,
            )
        raise ValueError(f"[EmbedConfig] {missing_reason}")

    final_model = selected_model or local_model
    final_size = override_size or infer_embedding_size(final_model, 384)
    return requested, requested, final_model, final_size, None


def resolve_compute_profile(settings: Settings) -> ResolvedComputeProfile:
    """
    Resolves COMPUTE_MODE ('auto' | 'cpu' | 'gpu') and active generation/embedding providers
    into consistent settings across LLM generation, embeddings, and faster-whisper.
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

    requested_gen, effective_gen, generation_model_id, fallback_reason = _resolve_generation_target(
        settings, is_gpu=is_gpu
    )
    req_emb, eff_emb, emb_model_id, emb_size, emb_fallback = _resolve_embedding_target(settings)

    return ResolvedComputeProfile(
        requested_mode=mode,
        active_device=active_device,
        cuda_available=cuda_available,
        whisper_compute_type=whisper_compute_type,
        whisper_model_id=whisper_model_id,
        requested_generation_backend=requested_gen,
        effective_generation_backend=effective_gen,
        generation_model_id=generation_model_id,
        generation_fallback_reason=fallback_reason,
        embedding_device=active_device,
        requested_embedding_backend=req_emb,
        effective_embedding_backend=eff_emb,
        embedding_model_id=emb_model_id,
        embedding_model_size=emb_size,
        embedding_fallback_reason=emb_fallback,
    )

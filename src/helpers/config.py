import os
from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Centralized application settings supporting CPU/GPU compute modes, dual DBs, and local/cloud providers."""

    # ========================= App Config =========================
    APP_NAME: str = "DMS Medical Chatbot"
    APP_VERSION: str = "1.0.0"
    APP_ENV: str = "development"
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    ALLOWED_CORS_ORIGINS: str = "http://localhost:3000,http://127.0.0.1:3000"

    # ========================= Compute Mode =========================
    COMPUTE_MODE: str = "auto"  # "auto" | "cpu" | "gpu"
    MODEL_CACHE_DIR: Optional[str] = None

    # ========================= Database =========================
    DATABASE_URL: str = "sqlite+aiosqlite:///./data/dms_hospital.db"

    # ========================= Vector DB =========================
    VECTOR_DB_BACKEND: str = "QDRANT"
    VECTOR_DB_PATH: str = "./data/qdrant_db"
    VECTOR_DB_DISTANCE_METHOD: str = "cosine"
    VECTOR_DB_TIMEOUT_SECONDS: float = 10.0

    # ========================= Active Generation Provider =========================
    # Options: "LOCAL" (Ollama / vLLM / LM Studio), "OPENROUTER", "OPENAI", "COHERE", "AZURE", "GEMINI"
    GENERATION_BACKEND: str = "LOCAL"
    ALLOW_LOCAL_FALLBACK: bool = True

    # 1) Local LLM Server (Ollama / vLLM / LM Studio — CPU/GPU auto unless LOCAL_MODEL_ID is set)
    LOCAL_API_URL: str = "http://localhost:11434/v1"
    LOCAL_API_KEY: str = "ollama"
    LOCAL_MODEL_CPU: str = "gemma3:4b"
    LOCAL_MODEL_GPU: str = "gemma3:4b"
    LOCAL_MODEL_ID: Optional[str] = None

    # 2) OpenRouter Cloud
    OPENROUTER_API_KEY: Optional[str] = None
    OPENROUTER_API_URL: str = "https://openrouter.ai/api/v1"
    OPENROUTER_MODEL_ID: str = "openai/gpt-4o-mini"

    # 3) OpenAI Direct (or custom OpenAI-compatible URL)
    OPENAI_API_KEY: Optional[str] = None
    OPENAI_API_URL: Optional[str] = None
    OPENAI_MODEL_ID: str = "gpt-4o-mini"

    # 4) Cohere Cloud
    COHERE_API_KEY: Optional[str] = None
    COHERE_MODEL_ID: str = "command-a-03-2025"

    # 5) Google Gemini Cloud (OpenAI-compatible chat completions endpoint)
    GEMINI_LLM_API_URL: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    GEMINI_MODEL_ID: str = "gemini-2.5-flash"

    # 5) Azure AI Foundry / Azure OpenAI
    AZURE_AUTH_MODE: str = "api_key"
    AZURE_OPENAI_ENDPOINT: Optional[str] = None
    AZURE_OPENAI_API_KEY: Optional[str] = None
    AZURE_OPENAI_API_VERSION: str = "2024-12-01-preview"
    AZURE_MODEL_ID: Optional[str] = None

    HF_TOKEN: Optional[str] = None

    # ========================= Embeddings =========================
    # Options: "LOCAL" (FastEmbed ONNX offline), "OPENROUTER", "OPENAI", "COHERE", "AZURE"
    EMBEDDING_BACKEND: str = "LOCAL"
    LOCAL_EMBEDDING_MODEL_ID: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    OPENROUTER_EMBEDDING_MODEL_ID: str = "openai/text-embedding-3-small"
    OPENAI_EMBEDDING_MODEL_ID: str = "text-embedding-3-small"
    COHERE_EMBEDDING_MODEL_ID: str = "embed-multilingual-v3.0"
    AZURE_EMBEDDING_MODEL_ID: Optional[str] = None
    # Optional explicit overrides (leave empty to use the selected backend's model/size above)
    EMBEDDING_MODEL_ID: Optional[str] = None
    EMBEDDING_MODEL_SIZE: Optional[int] = None

    @field_validator("EMBEDDING_MODEL_SIZE", mode="before")
    @classmethod
    def _empty_int_to_none(cls, value):
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        return value

    # ========================= Voice Input =========================
    # Options: "LOCAL" (faster-whisper offline) | "OPENAI" | "GROQ" | "DEEPGRAM" | "GEMINI"
    STT_BACKEND: str = "LOCAL"
    OPENAI_STT_API_KEY: Optional[str] = None
    OPENAI_STT_API_URL: Optional[str] = None
    OPENAI_STT_MODEL_ID: str = "whisper-1"
    DEEPGRAM_API_KEY: Optional[str] = None
    DEEPGRAM_MODEL_ID: str = "nova-3"
    DEEPGRAM_LANGUAGE: str = "multi"
    DEEPGRAM_ARABIC_LANGUAGE: str = "ar-EG"
    DEEPGRAM_API_URL: str = "https://api.deepgram.com/v1/listen"
    GEMINI_API_KEY: Optional[str] = None
    GEMINI_STT_MODEL_ID: str = "gemini-2.5-flash"
    GEMINI_API_BASE_URL: str = "https://generativelanguage.googleapis.com/v1beta"
    STT_TIMEOUT_SECONDS: float = 30.0
    WHISPER_MODEL_CPU: str = "small"
    WHISPER_MODEL_GPU: str = "large-v3-turbo"
    WHISPER_MODEL_ID: Optional[str] = None
    WHISPER_DEVICE: str = "auto"  # "auto" | "cpu" | "cuda"
    WHISPER_BEAM_SIZE: int = 5
    WHISPER_VAD_FILTER: bool = True
    WHISPER_INITIAL_PROMPT: Optional[str] = None
    WHISPER_COLLOQUIAL_PROMPT: str = (
        "استشارة طبية بالعامية المصرية والإنجليزية: عايز أحجز، عندي أعراض، يعني كده، مش عارف، إمتى"
    )
    WHISPER_PROMPT_MAX_CHARS: int = 500
    STT_LLM_POST_CORRECTION: bool = True
    STT_POST_CORRECTION_MAX_TOKENS: int = 220
    MAX_AUDIO_SIZE_MB: int = 25
    ALLOWED_AUDIO_EXTENSIONS: str = ".wav,.mp3,.m4a,.ogg,.webm,.weba,.flac,.mp4,.aac"

    @property
    def allowed_audio_extensions_set(self) -> set[str]:
        return {
            (ext.strip().lower() if ext.strip().startswith(".") else f".{ext.strip().lower()}")
            for ext in (self.ALLOWED_AUDIO_EXTENSIONS or "").split(",")
            if ext.strip()
        }

    # ========================= Generation, RAG & Memory Params =========================
    GENERATION_TIMEOUT_SECONDS: float = 60.0
    EMBEDDING_TIMEOUT_SECONDS: float = 15.0
    MAX_PROVIDER_RETRIES: int = 3
    INPUT_DEFAULT_MAX_CHARACTERS: int = 4000
    GENERATION_DEFAULT_MAX_TOKENS: int = 700
    GENERATION_DEFAULT_TEMPERATURE: float = 0.2
    RAG_TOP_K: int = 4
    RAG_SCORE_THRESHOLD: float = 0.22
    ROUTER_MAX_TOKENS: int = 300
    ROUTER_TEMPERATURE: float = 0.0
    SUMMARY_MAX_TOKENS: int = 220
    SUMMARY_TEMPERATURE: float = 0.1
    BOOKING_CANDIDATES_LIMIT: int = 8
    BOOKING_REF_PREFIX: str = "DMS"
    BOOKING_REQUIRE_PATIENT_DETAILS: bool = True
    CONVERSATION_MAX_MESSAGES_BEFORE_SUMMARY: int = 16
    CONVERSATION_WINDOW_SIZE: int = 8

    # ========================= Guardrails & Language =========================
    PRIMARY_LANG: str = "en"
    DEFAULT_LANG: str = "en"
    GUARDRAILS_KEYWORD_FILTER_ENABLED: bool = True
    MEDICAL_RED_FLAG_DETECTION_ENABLED: bool = True
    EMERGENCY_NUMBERS_EN: str = "123 in Egypt / 997 in Saudi Arabia"
    EMERGENCY_NUMBERS_AR: str = "123 في مصر / 997 في السعودية"

    # ========================= Optional Future Enterprise Hooks =========================
    ENCRYPTION_KEY: Optional[str] = None

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def db_dialect(self) -> str:
        url_lower = (self.DATABASE_URL or "").lower()
        if "postgresql" in url_lower:
            return "postgresql"
        return "sqlite"

    @property
    def resolved_database_url(self) -> str:
        """Resolves relative SQLite paths against PROJECT_ROOT regardless of CWD."""
        url = self.DATABASE_URL or ""
        if "sqlite" in url.lower() and ":///./" in url:
            prefix, rel_path = url.split(":///./", 1)
            abs_path = (PROJECT_ROOT / rel_path).as_posix()
            return f"{prefix}:///{abs_path}"
        return url

    @property
    def resolved_vector_db_path(self) -> str:
        """Resolves local embedded Qdrant path against PROJECT_ROOT while preserving URLs."""
        path = self.VECTOR_DB_PATH or ""
        if path.startswith(("http://", "https://")):
            return path
        p = Path(path)
        if not p.is_absolute():
            return str((PROJECT_ROOT / p).resolve())
        return path

    def configure_cache_env(self) -> None:
        """Directs HuggingFace/Torch/Whisper model caches to MODEL_CACHE_DIR when provided (keeps C: clean)."""
        if self.MODEL_CACHE_DIR and self.MODEL_CACHE_DIR.strip():
            cache_root = os.path.abspath(self.MODEL_CACHE_DIR.strip())
            os.makedirs(cache_root, exist_ok=True)
            os.environ.setdefault("HF_HOME", os.path.join(cache_root, "hf"))
            os.environ.setdefault("TORCH_HOME", os.path.join(cache_root, "torch"))
            os.environ.setdefault("SENTENCE_TRANSFORMERS_HOME", os.path.join(cache_root, "st"))
        if self.HF_TOKEN:
            os.environ.setdefault("HF_TOKEN", self.HF_TOKEN)


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.configure_cache_env()
    return settings

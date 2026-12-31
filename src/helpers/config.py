import os
from functools import lru_cache
from pathlib import Path
from typing import Optional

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

    # ========================= LLM Providers =========================
    GENERATION_BACKEND: str = "OPENAI"
    OPENAI_API_KEY: Optional[str] = "ollama"
    OPENAI_API_URL: Optional[str] = "http://localhost:11434/v1"
    GENERATION_MODEL_CPU: str = "qwen2.5:3b"
    GENERATION_MODEL_GPU: str = "qwen2.5:7b"
    GENERATION_MODEL_ID: Optional[str] = None

    COHERE_API_KEY: Optional[str] = None
    AZURE_AUTH_MODE: str = "api_key"
    AZURE_OPENAI_ENDPOINT: Optional[str] = None
    AZURE_OPENAI_API_KEY: Optional[str] = None
    AZURE_OPENAI_API_VERSION: str = "2024-12-01-preview"
    HF_TOKEN: Optional[str] = None

    # ========================= Embeddings =========================
    EMBEDDING_BACKEND: str = "LOCAL_FASTEMBED"
    EMBEDDING_MODEL_ID: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    EMBEDDING_MODEL_SIZE: int = 384

    # ========================= Voice Input =========================
    WHISPER_MODEL_CPU: str = "small"
    WHISPER_MODEL_GPU: str = "large-v3-turbo"
    WHISPER_MODEL_ID: Optional[str] = None
    MAX_AUDIO_SIZE_MB: int = 25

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

import logging
from typing import Any, Dict, List, Optional

from stores.llm.LLMEnums import DocumentTypeEnum
from stores.llm.LLMInterface import LLMInterface

logger = logging.getLogger("dms_medical.fastembed")

EMBEDDING_DIMENSIONS: Dict[str, int] = {
    "sentence-transformers/paraphrase-multilingual-minilm-l12-v2": 384,
    "baai/bge-m3": 1024,
    "intfloat/multilingual-e5-small": 384,
    "intfloat/multilingual-e5-large": 1024,
    "openai/text-embedding-3-small": 1536,
    "text-embedding-3-small": 1536,
    "openai/text-embedding-3-large": 3072,
    "text-embedding-3-large": 3072,
    "embed-multilingual-v3.0": 1024,
    "embed-english-v3.0": 1024,
    "qwen/qwen3-embedding-8b": 4096,
}


def infer_embedding_size(model_id: str, default_size: int = 384) -> int:
    """Infers vector dimension for known local and cloud multilingual embedding models."""
    if not model_id:
        return default_size
    key = model_id.strip().lower()
    if key in EMBEDDING_DIMENSIONS:
        return EMBEDDING_DIMENSIONS[key]
    if "qwen3-embedding-8b" in key:
        return 4096
    if "text-embedding-3-small" in key or "ada-002" in key:
        return 1536
    if "bge-m3" in key or "e5-large" in key or "cohere" in key or "embed-multilingual" in key or "embed-english" in key:
        return 1024
    if "large" in key and "minilm" not in key:
        return 3072
    if "small" in key or "minilm" in key:
        return 384
    if "nomic" in key:
        return 768
    return default_size


class LocalFastEmbedProvider(LLMInterface):
    """
    On-premise local embedding provider powered by Qdrant FastEmbed (ONNX Runtime).
    Supports CPU and optional CUDAExecutionProvider while accepting model selection from .env.
    """

    def __init__(
        self,
        device: str = "cpu",
        cache_dir: Optional[str] = None,
        default_input_max_characters: int = 4000,
    ):
        self.device = (device or "cpu").lower()
        self.cache_dir = cache_dir
        self.default_input_max_characters = default_input_max_characters
        self.generation_model_id: Optional[str] = None
        self.embedding_model_id: Optional[str] = None
        self.embedding_size: Optional[int] = None
        self._embedder_cache: Dict[str, Any] = {}

    def set_generation_model(self, model_id: str):
        self.generation_model_id = model_id

    def set_embedding_model(self, model_id: str, embedding_size: int):
        self.embedding_model_id = model_id
        self.embedding_size = infer_embedding_size(model_id, embedding_size or 384)

    def construct_prompt(self, prompt: str, role: str):
        return {"role": role, "content": prompt}

    def generate_text(self, *args, **kwargs):
        raise NotImplementedError(
            "LocalFastEmbedProvider is an embedding-only provider. "
            "Use OPENAI / AZURE / COHERE for text generation."
        )

    def _get_embedder(self, model_id: str):
        if model_id in self._embedder_cache:
            return self._embedder_cache[model_id]

        from fastembed import TextEmbedding

        # Register intfloat/multilingual-e5-small if selected (not in built-in catalog by default)
        if model_id.strip().lower() == "intfloat/multilingual-e5-small":
            from fastembed.common.model_description import ModelSource, PoolingType

            supported = {m["model"].lower() for m in TextEmbedding.list_supported_models()}
            if "intfloat/multilingual-e5-small" not in supported:
                TextEmbedding.add_custom_model(
                    model="intfloat/multilingual-e5-small",
                    pooling=PoolingType.MEAN,
                    normalization=True,
                    sources=ModelSource(hf="intfloat/multilingual-e5-small"),
                    dim=384,
                    model_file="onnx/model.onnx",
                )

        providers: List[str] = ["CPUExecutionProvider"]
        if self.device == "cuda":
            try:
                import onnxruntime as ort

                available = set(ort.get_available_providers())
                if "CUDAExecutionProvider" in available:
                    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
                else:
                    logger.info(
                        "CUDAExecutionProvider not installed in onnxruntime; using CPUExecutionProvider directly."
                    )
            except Exception:
                providers = ["CPUExecutionProvider"]

        kwargs: Dict[str, Any] = {"model_name": model_id, "providers": providers}
        if self.cache_dir:
            kwargs["cache_dir"] = self.cache_dir

        def _init_with_offline_first(init_kwargs: Dict[str, Any]):
            try:
                return TextEmbedding(**init_kwargs, local_files_only=True)
            except Exception:
                return TextEmbedding(**init_kwargs)

        try:
            embedder = _init_with_offline_first(kwargs)
        except Exception as exc:
            if self.device == "cuda":
                logger.warning(
                    "CUDAExecutionProvider unavailable for FastEmbed (%s); falling back to CPUExecutionProvider.",
                    exc,
                )
                kwargs["providers"] = ["CPUExecutionProvider"]
                embedder = _init_with_offline_first(kwargs)
            else:
                raise

        self._embedder_cache[model_id] = embedder
        logger.info("Initialized FastEmbed model '%s' on providers=%s", model_id, kwargs["providers"])
        return embedder

    @staticmethod
    def _prepare_e5_prefixes(texts: List[str], model_id: str, document_type: Optional[str]) -> List[str]:
        """E5 family models expect 'query: ' or 'passage: ' prefixes for optimal retrieval."""
        if "e5" not in (model_id or "").lower():
            return texts
        prefix = "query: " if document_type == DocumentTypeEnum.QUERY.value else "passage: "
        return [t if t.startswith(("query: ", "passage: ")) else f"{prefix}{t}" for t in texts]

    def embed_text(
        self,
        text: Any,
        document_type: str = None,
        model_id: str = None,
        request_id: Optional[str] = None,
        **kwargs,
    ):
        target_model = model_id or self.embedding_model_id
        if not target_model:
            raise ValueError("Embedding model_id is not configured for LocalFastEmbedProvider.")

        is_list = isinstance(text, list)
        raw_texts = text if is_list else [text]
        cleaned = [
            (t or "")[: self.default_input_max_characters].strip() for t in raw_texts
        ]
        prepared = self._prepare_e5_prefixes(cleaned, target_model, document_type)

        embedder = self._get_embedder(target_model)
        vectors = [vec.tolist() for vec in embedder.embed(prepared)]
        return vectors if is_list else vectors[0]

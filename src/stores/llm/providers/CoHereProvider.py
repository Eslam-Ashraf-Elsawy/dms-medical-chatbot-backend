import logging
from typing import Any, Dict, List, Optional

import cohere
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

try:
    from cohere.core.api_error import ApiError
except (ImportError, ModuleNotFoundError, AttributeError):
    class ApiError(Exception):
        pass

from helpers.config import get_settings
from stores.llm.LLMEnums import CoHereEnums, DocumentTypeEnum
from stores.llm.LLMInterface import LLMInterface

logger = logging.getLogger("dms_medical.llm.cohere")


def _is_retryable_cohere_error(exc: BaseException) -> bool:
    """Retry transient network/timeout/429/5xx errors; fail fast on 400/401/403/404."""
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    status = getattr(exc, "status_code", None)
    if status is not None:
        return status in (408, 429) or status >= 500
    return isinstance(exc, ApiError)


class CoHereProvider(LLMInterface):
    """Cohere LLM & multilingual embedding provider."""

    def __init__(
        self,
        api_key: str,
        default_input_max_characters: int = 4000,
        default_generation_max_output_tokens: int = 700,
        default_generation_temperature: float = 0.2,
    ):
        self.api_key = api_key
        self.default_input_max_characters = default_input_max_characters
        self.default_generation_max_output_tokens = default_generation_max_output_tokens
        self.default_generation_temperature = default_generation_temperature

        self.generation_model_id: Optional[str] = None
        self.embedding_model_id: Optional[str] = None
        self.embedding_size: Optional[int] = None
        self.enums = CoHereEnums

        settings = get_settings()
        self.client = cohere.Client(
            api_key=self.api_key,
            timeout=settings.GENERATION_TIMEOUT_SECONDS,
        )

    def set_generation_model(self, model_id: str):
        self.generation_model_id = model_id

    def set_embedding_model(self, model_id: str, embedding_size: int):
        self.embedding_model_id = model_id
        self.embedding_size = embedding_size

    def process_text(self, text: str) -> str:
        return (text or "")[: self.default_input_max_characters].strip()

    def construct_prompt(self, prompt: str, role: str) -> Dict[str, str]:
        return {"role": role, "message": prompt}

    @retry(
        stop=stop_after_attempt(get_settings().MAX_PROVIDER_RETRIES),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        retry=retry_if_exception(_is_retryable_cohere_error),
        reraise=True,
    )
    def _chat_with_retry(
        self,
        model_id: str,
        chat_history: list,
        prompt: str,
        temperature: float,
        max_tokens: int,
        preamble: Optional[str] = None,
        response_format: Optional[Dict[str, Any]] = None,
    ):
        settings = get_settings()
        chat_kwargs: Dict[str, Any] = {
            "model": model_id,
            "chat_history": chat_history,
            "message": self.process_text(prompt),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "request_options": {
                "max_retries": 0,
                "timeout_in_seconds": int(max(1, settings.GENERATION_TIMEOUT_SECONDS)),
            },
        }
        if preamble:
            chat_kwargs["preamble"] = preamble
        if response_format is not None:
            chat_kwargs["response_format"] = response_format

        try:
            return self.client.chat(**chat_kwargs)
        except ApiError as exc:
            status = getattr(exc, "status_code", None)
            if "response_format" in chat_kwargs and status in (400, 422):
                logger.warning(
                    "Cohere model '%s' rejected response_format; retrying once without it.",
                    model_id,
                )
                chat_kwargs.pop("response_format", None)
                return self.client.chat(**chat_kwargs)
            raise

    @retry(
        stop=stop_after_attempt(get_settings().MAX_PROVIDER_RETRIES),
        wait=wait_exponential(multiplier=1, min=1, max=5),
        retry=retry_if_exception(_is_retryable_cohere_error),
        reraise=True,
    )
    def _embed_with_retry(self, model_id: str, texts: list, input_type: str):
        settings = get_settings()
        return self.client.embed(
            model=model_id,
            texts=texts,
            input_type=input_type,
            embedding_types=["float"],
            request_options={
                "max_retries": 0,
                "timeout_in_seconds": int(max(1, settings.EMBEDDING_TIMEOUT_SECONDS)),
            },
        )

    def generate_text(
        self,
        prompt: str,
        chat_history: list = None,
        max_output_tokens: int = None,
        temperature: float = None,
        usage_out: dict = None,
        model_id: str = None,
        request_id: Optional[str] = None,
        **kwargs,
    ):
        model_to_use = model_id or self.generation_model_id
        if not model_to_use:
            return None

        system_parts: List[str] = []
        explicit_preamble = kwargs.get("preamble")
        if explicit_preamble:
            system_parts.append(str(explicit_preamble).strip())

        cleaned_history: List[Dict[str, str]] = []
        for msg in (chat_history or []):
            role = str(msg.get("role", "")).strip()
            text = msg.get("message") if "message" in msg else msg.get("content", "")
            if role.upper() == CoHereEnums.SYSTEM.value:
                if text:
                    system_parts.append(str(text).strip())
            else:
                cleaned_history.append({"role": role or CoHereEnums.USER.value, "message": text})

        preamble = "\n\n".join(part for part in system_parts if part) or None

        response = self._chat_with_retry(
            model_id=model_to_use,
            chat_history=cleaned_history,
            prompt=prompt,
            temperature=temperature if temperature is not None else self.default_generation_temperature,
            max_tokens=max_output_tokens or self.default_generation_max_output_tokens,
            preamble=preamble,
            response_format=kwargs.get("response_format"),
        )
        if not response or not response.text:
            return None

        if usage_out is not None and getattr(response, "meta", None) and getattr(response.meta, "tokens", None):
            tokens = response.meta.tokens
            in_tok = getattr(tokens, "input_tokens", 0) or 0
            out_tok = getattr(tokens, "output_tokens", 0) or 0
            usage_out["prompt_tokens"] = in_tok
            usage_out["completion_tokens"] = out_tok
            usage_out["total_tokens"] = in_tok + out_tok

        return response.text

    def embed_text(
        self,
        text: Any,
        document_type: str = None,
        model_id: str = None,
        request_id: Optional[str] = None,
        **kwargs,
    ):
        model_to_use = model_id or self.embedding_model_id
        if not model_to_use:
            return None

        input_type = (
            CoHereEnums.QUERY.value
            if document_type == DocumentTypeEnum.QUERY.value
            else CoHereEnums.DOCUMENT.value
        )
        is_list = isinstance(text, list)
        texts = [self.process_text(t) for t in text] if is_list else [self.process_text(text)]
        response = self._embed_with_retry(model_id=model_to_use, texts=texts, input_type=input_type)
        if not response or not response.embeddings or not hasattr(response.embeddings, "float"):
            return None

        embeddings = response.embeddings.float
        return embeddings if is_list else embeddings[0]

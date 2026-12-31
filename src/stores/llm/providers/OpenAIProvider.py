import logging
from typing import Any, Dict, Optional

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    BadRequestError,
    OpenAI,
    RateLimitError,
)
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from helpers.config import get_settings
from stores.llm.LLMEnums import OpenAIEnums
from stores.llm.LLMInterface import LLMInterface

logger = logging.getLogger("dms_medical.llm.openai")


def _is_retryable_openai_error(exc: BaseException) -> bool:
    """Retry transient network/rate-limit/5xx errors; fail fast on 400/401/403/404."""
    if isinstance(exc, (RateLimitError, APIConnectionError, APITimeoutError)):
        return True
    if isinstance(exc, APIStatusError):
        status = getattr(exc, "status_code", None)
        return status is None or status in (408, 429) or status >= 500
    return False


class OpenAIProvider(LLMInterface):
    """
    OpenAI-compatible LLM provider supporting Local Ollama (/v1), OpenRouter, vLLM, and OpenAI Cloud.
    """

    def __init__(
        self,
        api_key: str,
        api_url: Optional[str] = None,
        default_input_max_characters: int = 4000,
        default_generation_max_output_tokens: int = 700,
        default_generation_temperature: float = 0.2,
    ):
        self.api_key = api_key or "ollama"
        self.api_url = api_url
        self.default_input_max_characters = default_input_max_characters
        self.default_generation_max_output_tokens = default_generation_max_output_tokens
        self.default_generation_temperature = default_generation_temperature

        self.generation_model_id: Optional[str] = None
        self.embedding_model_id: Optional[str] = None
        self.embedding_size: Optional[int] = None
        self.enums = OpenAIEnums

        settings = get_settings()
        client_params: Dict[str, Any] = {
            "api_key": self.api_key,
            "timeout": settings.GENERATION_TIMEOUT_SECONDS,
            "max_retries": 0,
        }
        if self.api_url:
            client_params["base_url"] = self.api_url
            if "openrouter.ai" in self.api_url.lower():
                client_params["default_headers"] = {"X-Title": settings.APP_NAME}

        self.client = OpenAI(**client_params)

    def set_generation_model(self, model_id: str):
        self.generation_model_id = model_id

    def set_embedding_model(self, model_id: str, embedding_size: int):
        self.embedding_model_id = model_id
        self.embedding_size = embedding_size

    def process_text(self, text: str) -> str:
        return (text or "")[: self.default_input_max_characters].strip()

    def construct_prompt(self, prompt: str, role: str) -> Dict[str, str]:
        return {"role": role, "content": prompt}

    def generate_text(
        self,
        prompt: str,
        chat_history: list = None,
        max_output_tokens: int = None,
        temperature: float = None,
        usage_out: dict = None,
        model_id: str = None,
        request_id: Optional[str] = None,
        response_format: Optional[Dict[str, Any]] = None,
        **kwargs,
    ):
        if not self.client:
            logger.error("OpenAI client is not initialized.")
            return None

        model_to_use = model_id or self.generation_model_id
        if not model_to_use:
            logger.error("Generation model_id is not configured.")
            return None

        max_tokens = max_output_tokens or self.default_generation_max_output_tokens
        temp = temperature if temperature is not None else self.default_generation_temperature

        # Copy history to avoid mutating caller list across turns
        messages = list(chat_history) if chat_history else []
        messages.append(self.construct_prompt(prompt=prompt, role=OpenAIEnums.USER.value))

        tag = f" [request_id={request_id}]" if request_id else ""
        logger.info("Generating text with OpenAI-compatible model '%s'%s", model_to_use, tag)

        response = self._chat_completion_with_retry(
            model_id=model_to_use,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temp,
            response_format=response_format,
        )

        if not response or not response.choices or not response.choices[0].message:
            logger.error("Empty response from OpenAI-compatible model%s", tag)
            return None

        if usage_out is not None and response.usage:
            usage_out["prompt_tokens"] = response.usage.prompt_tokens or 0
            usage_out["completion_tokens"] = response.usage.completion_tokens or 0
            usage_out["total_tokens"] = response.usage.total_tokens or 0

        content = response.choices[0].message.content
        if not content or not content.strip():
            finish_reason = getattr(response.choices[0], "finish_reason", None)
            logger.warning(
                "Model '%s' returned empty content (finish_reason=%s)%s",
                model_to_use,
                finish_reason,
                tag,
            )
            return None

        return content

    def embed_text(
        self,
        text: Any,
        document_type: str = None,
        model_id: str = None,
        request_id: Optional[str] = None,
        **kwargs,
    ):
        if not self.client:
            return None

        model_to_use = model_id or self.embedding_model_id
        if not model_to_use:
            logger.error("Embedding model_id is not configured.")
            return None

        is_list = isinstance(text, list)
        texts = [self.process_text(t) for t in text] if is_list else [self.process_text(text)]
        response = self._embeddings_create_with_retry(model_id=model_to_use, input_data=texts)
        if not response or not response.data:
            return None

        embeddings = [item.embedding for item in response.data]
        return embeddings if is_list else embeddings[0]

    @retry(
        stop=stop_after_attempt(get_settings().MAX_PROVIDER_RETRIES),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        retry=retry_if_exception(_is_retryable_openai_error),
        reraise=True,
    )
    def _chat_completion_with_retry(
        self,
        model_id: str,
        messages: list,
        max_tokens: int,
        temperature: float,
        response_format: Optional[Dict[str, Any]] = None,
    ):
        params: Dict[str, Any] = {
            "model": model_id,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if response_format is not None:
            params["response_format"] = response_format
        try:
            return self.client.chat.completions.create(**params)
        except BadRequestError:
            if "response_format" in params:
                logger.warning(
                    "Model '%s' rejected response_format; retrying once without it.",
                    model_id,
                )
                params.pop("response_format", None)
                return self.client.chat.completions.create(**params)
            raise

    @retry(
        stop=stop_after_attempt(get_settings().MAX_PROVIDER_RETRIES),
        wait=wait_exponential(multiplier=1, min=1, max=5),
        retry=retry_if_exception(_is_retryable_openai_error),
        reraise=True,
    )
    def _embeddings_create_with_retry(self, model_id: str, input_data: list):
        return self.client.embeddings.create(
            model=model_id,
            input=input_data,
            timeout=get_settings().EMBEDDING_TIMEOUT_SECONDS,
        )

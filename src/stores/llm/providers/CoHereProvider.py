import logging
from typing import Any, Dict, Optional

import cohere
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from helpers.config import get_settings
from stores.llm.LLMEnums import CoHereEnums, DocumentTypeEnum
from stores.llm.LLMInterface import LLMInterface

logger = logging.getLogger("dms_medical.llm.cohere")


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
        retry=retry_if_exception_type(Exception),
        reraise=True,
    )
    def _chat_with_retry(
        self,
        model_id: str,
        chat_history: list,
        prompt: str,
        temperature: float,
        max_tokens: int,
    ):
        return self.client.chat(
            model=model_id,
            chat_history=chat_history,
            message=self.process_text(prompt),
            temperature=temperature,
            max_tokens=max_tokens,
        )

    @retry(
        stop=stop_after_attempt(get_settings().MAX_PROVIDER_RETRIES),
        wait=wait_exponential(multiplier=1, min=1, max=5),
        retry=retry_if_exception_type(Exception),
        reraise=True,
    )
    def _embed_with_retry(self, model_id: str, texts: list, input_type: str):
        return self.client.embed(
            model=model_id,
            texts=texts,
            input_type=input_type,
            embedding_types=["float"],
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

        response = self._chat_with_retry(
            model_id=model_to_use,
            chat_history=list(chat_history) if chat_history else [],
            prompt=prompt,
            temperature=temperature if temperature is not None else self.default_generation_temperature,
            max_tokens=max_output_tokens or self.default_generation_max_output_tokens,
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

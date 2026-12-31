import logging
from typing import Any, Dict, Optional

from openai import APIConnectionError, APIStatusError, APITimeoutError, AzureOpenAI, RateLimitError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from helpers.config import get_settings
from stores.llm.LLMEnums import OpenAIEnums
from stores.llm.LLMInterface import LLMInterface

logger = logging.getLogger("dms_medical.llm.azure")


class AzureProvider(LLMInterface):
    """Azure OpenAI provider supporting API key and Managed Identity authentication."""

    def __init__(
        self,
        endpoint: str,
        api_version: str,
        api_key: Optional[str] = None,
        default_input_max_characters: int = 4000,
        default_generation_max_output_tokens: int = 700,
        default_generation_temperature: float = 0.2,
    ):
        self.endpoint = endpoint
        self.api_version = api_version
        self.api_key = api_key
        self.default_input_max_characters = default_input_max_characters
        self.default_generation_max_output_tokens = default_generation_max_output_tokens
        self.default_generation_temperature = default_generation_temperature

        self.generation_model_id: Optional[str] = None
        self.embedding_model_id: Optional[str] = None
        self.embedding_size: Optional[int] = None
        self.enums = OpenAIEnums

        settings = get_settings()
        auth_mode = settings.AZURE_AUTH_MODE

        if auth_mode == "managed_identity":
            from azure.identity import DefaultAzureCredential, get_bearer_token_provider

            credential = DefaultAzureCredential()
            token_provider = get_bearer_token_provider(
                credential, "https://cognitiveservices.azure.com/.default"
            )
            self.client = AzureOpenAI(
                azure_endpoint=self.endpoint,
                azure_ad_token_provider=token_provider,
                api_version=self.api_version,
                timeout=settings.GENERATION_TIMEOUT_SECONDS,
                max_retries=0,
            )
        elif auth_mode == "api_key":
            if not self.api_key:
                raise ValueError("AZURE_AUTH_MODE is 'api_key' but AZURE_OPENAI_API_KEY is missing.")
            self.client = AzureOpenAI(
                azure_endpoint=self.endpoint,
                api_key=self.api_key,
                api_version=self.api_version,
                timeout=settings.GENERATION_TIMEOUT_SECONDS,
                max_retries=0,
            )
        else:
            raise ValueError(f"Unsupported AZURE_AUTH_MODE: {auth_mode}")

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
        model_to_use = model_id or self.generation_model_id
        if not model_to_use:
            return None

        messages = list(chat_history) if chat_history else []
        messages.append(self.construct_prompt(prompt=prompt, role=OpenAIEnums.USER.value))

        response = self._chat_completion_with_retry(
            model_id=model_to_use,
            messages=messages,
            max_tokens=max_output_tokens or self.default_generation_max_output_tokens,
            temperature=temperature if temperature is not None else self.default_generation_temperature,
            response_format=response_format,
        )
        if not response or not response.choices or not response.choices[0].message:
            return None

        if usage_out is not None and response.usage:
            usage_out["prompt_tokens"] = response.usage.prompt_tokens or 0
            usage_out["completion_tokens"] = response.usage.completion_tokens or 0
            usage_out["total_tokens"] = response.usage.total_tokens or 0

        return response.choices[0].message.content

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
        retry=retry_if_exception_type(
            (RateLimitError, APIConnectionError, APITimeoutError)
        ),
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
        except APIStatusError as exc:
            status = getattr(exc, "status_code", None)
            if "response_format" in params and status == 400:
                logger.warning(
                    "Azure deployment '%s' rejected response_format; retrying once without it.",
                    model_id,
                )
                params.pop("response_format", None)
                return self.client.chat.completions.create(**params)
            raise

    @retry(
        stop=stop_after_attempt(get_settings().MAX_PROVIDER_RETRIES),
        wait=wait_exponential(multiplier=1, min=1, max=5),
        retry=retry_if_exception_type(
            (RateLimitError, APIConnectionError, APITimeoutError)
        ),
        reraise=True,
    )
    def _embeddings_create_with_retry(self, model_id: str, input_data: list):
        return self.client.embeddings.create(
            model=model_id,
            input=input_data,
            timeout=get_settings().EMBEDDING_TIMEOUT_SECONDS,
        )

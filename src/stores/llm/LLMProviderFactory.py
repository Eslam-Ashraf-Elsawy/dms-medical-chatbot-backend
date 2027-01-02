from typing import Optional

from helpers.compute import ResolvedComputeProfile
from helpers.config import Settings
from stores.llm.LLMEnums import LLMEnums
from stores.llm.providers.LocalFastEmbedProvider import LocalFastEmbedProvider
from stores.llm.providers.OpenAIProvider import OpenAIProvider


class LLMProviderFactory:
    """Factory creating generation and embedding providers from .env + resolved compute profile."""

    def __init__(self, config: Settings, compute_profile: Optional[ResolvedComputeProfile] = None):
        self.config = config
        self.compute_profile = compute_profile

    def create(self, provider: str):
        provider_upper = (provider or "").strip().upper()
        if provider_upper in ("OLLAMA", "LOCAL_OLLAMA", "LOCAL_LLM", "LMSTUDIO", "VLLM"):
            provider_upper = LLMEnums.LOCAL.value

        if provider_upper == LLMEnums.LOCAL.value:
            return OpenAIProvider(
                api_key=self.config.LOCAL_API_KEY,
                api_url=self.config.LOCAL_API_URL,
                default_input_max_characters=self.config.INPUT_DEFAULT_MAX_CHARACTERS,
                default_generation_max_output_tokens=self.config.GENERATION_DEFAULT_MAX_TOKENS,
                default_generation_temperature=self.config.GENERATION_DEFAULT_TEMPERATURE,
            )

        if provider_upper == LLMEnums.OPENROUTER.value:
            return OpenAIProvider(
                api_key=self.config.OPENROUTER_API_KEY,
                api_url=self.config.OPENROUTER_API_URL,
                default_input_max_characters=self.config.INPUT_DEFAULT_MAX_CHARACTERS,
                default_generation_max_output_tokens=self.config.GENERATION_DEFAULT_MAX_TOKENS,
                default_generation_temperature=self.config.GENERATION_DEFAULT_TEMPERATURE,
            )

        if provider_upper == LLMEnums.OPENAI.value:
            return OpenAIProvider(
                api_key=self.config.OPENAI_API_KEY,
                api_url=self.config.OPENAI_API_URL or None,
                default_input_max_characters=self.config.INPUT_DEFAULT_MAX_CHARACTERS,
                default_generation_max_output_tokens=self.config.GENERATION_DEFAULT_MAX_TOKENS,
                default_generation_temperature=self.config.GENERATION_DEFAULT_TEMPERATURE,
            )

        if provider_upper == LLMEnums.COHERE.value:
            from stores.llm.providers.CoHereProvider import CoHereProvider

            return CoHereProvider(
                api_key=self.config.COHERE_API_KEY,
                default_input_max_characters=self.config.INPUT_DEFAULT_MAX_CHARACTERS,
                default_generation_max_output_tokens=self.config.GENERATION_DEFAULT_MAX_TOKENS,
                default_generation_temperature=self.config.GENERATION_DEFAULT_TEMPERATURE,
            )

        if provider_upper == LLMEnums.AZURE.value:
            from stores.llm.providers.AzureProvider import AzureProvider

            return AzureProvider(
                endpoint=self.config.AZURE_OPENAI_ENDPOINT,
                api_version=self.config.AZURE_OPENAI_API_VERSION,
                api_key=self.config.AZURE_OPENAI_API_KEY,
                default_input_max_characters=self.config.INPUT_DEFAULT_MAX_CHARACTERS,
                default_generation_max_output_tokens=self.config.GENERATION_DEFAULT_MAX_TOKENS,
                default_generation_temperature=self.config.GENERATION_DEFAULT_TEMPERATURE,
            )

        if provider_upper == LLMEnums.GEMINI.value:
            return OpenAIProvider(
                api_key=self.config.GEMINI_API_KEY,
                api_url=self.config.GEMINI_LLM_API_URL,
                default_input_max_characters=self.config.INPUT_DEFAULT_MAX_CHARACTERS,
                default_generation_max_output_tokens=self.config.GENERATION_DEFAULT_MAX_TOKENS,
                default_generation_temperature=self.config.GENERATION_DEFAULT_TEMPERATURE,
            )

        if provider_upper in (LLMEnums.LOCAL_FASTEMBED.value, "LOCAL_FASTEMBED", "FASTEMBED"):
            device = self.compute_profile.embedding_device if self.compute_profile else "cpu"
            return LocalFastEmbedProvider(
                device=device,
                cache_dir=self.config.MODEL_CACHE_DIR,
                default_input_max_characters=self.config.INPUT_DEFAULT_MAX_CHARACTERS,
            )

        return None

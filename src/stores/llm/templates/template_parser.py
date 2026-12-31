import importlib
import os
from typing import Dict, Optional


class TemplateParser:
    """Resolves locale-specific string.Template prompts with graceful fallback to default_language."""

    def __init__(self, language: Optional[str] = None, default_language: str = "en"):
        self.current_path = os.path.dirname(os.path.abspath(__file__))
        self.default_language = default_language
        self.language = default_language
        self.set_language(language)

    def set_language(self, language: Optional[str]):
        if not language:
            self.language = self.default_language
            return
        language_path = os.path.join(self.current_path, "locales", language)
        self.language = language if os.path.exists(language_path) else self.default_language

    def get(self, group: str, key: str, vars: Optional[Dict] = None) -> Optional[str]:
        return self.get_for_lang(self.language, group, key, vars or {})

    def get_for_lang(
        self, language: Optional[str], group: str, key: str, vars: Optional[Dict] = None
    ) -> Optional[str]:
        if not group or not key:
            return None

        target_lang = language or self.default_language
        group_path = os.path.join(self.current_path, "locales", target_lang, f"{group}.py")
        if not os.path.exists(group_path):
            target_lang = self.default_language
            group_path = os.path.join(self.current_path, "locales", target_lang, f"{group}.py")

        if not os.path.exists(group_path):
            return None

        module = importlib.import_module(f"stores.llm.templates.locales.{target_lang}.{group}")
        template = getattr(module, key, None)
        if template is None:
            return None
        return template.safe_substitute(vars or {})

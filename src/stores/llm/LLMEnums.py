from enum import Enum


class LLMEnums(str, Enum):
    LOCAL = "LOCAL"
    OPENROUTER = "OPENROUTER"
    OPENAI = "OPENAI"
    COHERE = "COHERE"
    AZURE = "AZURE"
    GEMINI = "GEMINI"
    LOCAL_FASTEMBED = "LOCAL_FASTEMBED"


class OpenAIEnums(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


class CoHereEnums(str, Enum):
    SYSTEM = "SYSTEM"
    USER = "USER"
    ASSISTANT = "CHATBOT"
    DOCUMENT = "search_document"
    QUERY = "search_query"


class DocumentTypeEnum(str, Enum):
    DOCUMENT = "document"
    QUERY = "query"

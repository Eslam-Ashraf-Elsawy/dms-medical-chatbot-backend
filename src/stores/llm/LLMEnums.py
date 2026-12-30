from enum import Enum


class LLMEnums(str, Enum):
    OPENAI = "OPENAI"
    COHERE = "COHERE"
    AZURE = "AZURE"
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

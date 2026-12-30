class DMSMedicalError(Exception):
    """Base application exception."""


class DatabaseError(DMSMedicalError):
    """Raised on database initialization or query failures."""


class ProviderConfigurationError(DMSMedicalError):
    """Raised when an LLM, embedding, or vector provider is misconfigured."""


class AudioValidationError(DMSMedicalError):
    """Raised when an uploaded audio file fails type or size validation."""


class SessionConflictError(DMSMedicalError):
    """Raised on optimistic concurrency conflict while updating a chat session."""

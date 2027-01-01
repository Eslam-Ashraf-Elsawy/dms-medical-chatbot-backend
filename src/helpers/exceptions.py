class DMSMedicalError(Exception):
    """Base application exception."""


class DatabaseError(DMSMedicalError):
    """Raised on database initialization or query failures."""


class ProviderConfigurationError(DMSMedicalError):
    """Raised when an LLM, embedding, or vector provider is misconfigured."""


class AudioValidationError(DMSMedicalError):
    """Raised when an uploaded audio file fails type or size validation."""

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


class TranscriptionError(DMSMedicalError):
    """Raised when speech-to-text transcription fails or yields empty output."""

    def __init__(self, message: str, status_code: int = 422):
        super().__init__(message)
        self.status_code = status_code


class SessionConflictError(DMSMedicalError):
    """Raised on optimistic concurrency conflict while updating a chat session."""

"""Excepciones propias para distinguir fallos esperables de errores internos."""
from __future__ import annotations


class AutoClipperError(Exception):
    """Error base con mensaje apto para mostrar al usuario."""


class VideoValidationError(AutoClipperError):
    pass


class AudioExtractionError(AutoClipperError):
    pass


class TranscriptionError(AutoClipperError):
    pass


class OllamaError(AutoClipperError):
    pass


class OllamaConnectionError(OllamaError):
    pass


class OllamaValidationError(OllamaError):
    """La respuesta del modelo no pasó la validación Pydantic tras los reintentos."""

    def __init__(self, message: str, attempts: int = 1, last_response: str = ""):
        super().__init__(message)
        self.attempts = attempts
        self.last_response = last_response


class AnalysisError(AutoClipperError):
    pass


class RenderingError(AutoClipperError):
    pass


class ExportError(AutoClipperError):
    pass


class JobCancelled(AutoClipperError):
    pass

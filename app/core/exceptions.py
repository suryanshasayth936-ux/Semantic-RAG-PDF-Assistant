"""Custom domain exceptions and FastAPI global exception handlers."""

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from app.core.logging import get_logger

logger = get_logger(__name__)


class AppError(Exception):
    """Base application error with HTTP status and machine-readable code."""

    def __init__(
        self,
        message: str,
        status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR,
        error_code: str = "internal_error",
        details: dict | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code
        self.details = details or {}


class DocumentNotFoundError(AppError):
    """Raised when a requested PDF document does not exist."""

    def __init__(self, document_id: str) -> None:
        super().__init__(
            message=f"Document '{document_id}' was not found.",
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="document_not_found",
            details={"document_id": document_id},
        )


class InvalidPDFError(AppError):
    """Raised when an uploaded file is not a valid or readable PDF."""

    def __init__(self, message: str, details: dict | None = None) -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="invalid_pdf",
            details=details,
        )


class PayloadTooLargeError(AppError):
    """Raised when an uploaded file exceeds configured maximum size."""

    def __init__(self, max_mb: int) -> None:
        super().__init__(
            message=f"Uploaded file exceeds maximum allowed size of {max_mb} MB.",
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            error_code="payload_too_large",
            details={"max_upload_size_mb": max_mb},
        )


class EmbeddingServiceError(AppError):
    """Raised when Gemini embedding generation fails."""

    def __init__(self, message: str, details: dict | None = None) -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_502_BAD_GATEWAY,
            error_code="embedding_error",
            details=details,
        )


class VectorStoreError(AppError):
    """Raised when vector database operations fail."""

    def __init__(self, message: str, details: dict | None = None) -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="vector_store_error",
            details=details,
        )


class GenerationServiceError(AppError):
    """Raised when Gemini answer generation fails."""

    def __init__(self, message: str, details: dict | None = None) -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_502_BAD_GATEWAY,
            error_code="generation_error",
            details=details,
        )


class ConfigurationError(AppError):
    """Raised when required configuration such as GEMINI_API_KEY is missing."""

    def __init__(self, message: str) -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            error_code="configuration_error",
        )


def register_exception_handlers(app: FastAPI) -> None:
    """Attach global domain and fallback exception handlers to FastAPI app."""

    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        logger.warning(
            "Domain error [%s] on %s %s: %s",
            exc.error_code,
            request.method,
            request.url.path,
            exc.message,
        )
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "code": exc.error_code,
                    "message": exc.message,
                    "details": exc.details,
                }
            },
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception(
            "Unhandled exception on %s %s",
            request.method,
            request.url.path,
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "error": {
                    "code": "internal_server_error",
                    "message": "An unexpected internal error occurred.",
                    "details": {},
                }
            },
        )

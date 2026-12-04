from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.core.logging import get_logger

logger = get_logger(__name__)


class AppError(Exception):
    """Base application exception mapped to a consistent JSON error payload."""

    def __init__(self, code: str, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


class MediaValidationError(AppError):
    """Raised when an uploaded or probed media file fails validation."""

    def __init__(self, message: str, status_code: int = 400, code: str = "MEDIA_VALIDATION_ERROR") -> None:
        super().__init__(code=code, message=message, status_code=status_code)


class ProjectNotFoundError(AppError):
    """Raised when a requested project does not exist."""

    def __init__(self, project_id: str) -> None:
        super().__init__(
            code="PROJECT_NOT_FOUND",
            message=f"Project '{project_id}' was not found.",
            status_code=404,
        )


class UnsupportedLanguageError(AppError):
    """Raised when a source or target language is not supported."""

    def __init__(self, message: str) -> None:
        super().__init__(code="UNSUPPORTED_LANGUAGE", message=message, status_code=400)


class AudioExtractionError(AppError):
    """Raised when FFmpeg fails to extract audio from a video."""

    def __init__(self, message: str) -> None:
        super().__init__(code="AUDIO_EXTRACTION_ERROR", message=message, status_code=500)


class TranscriptionError(AppError):
    """Raised when speech transcription fails."""

    def __init__(self, message: str) -> None:
        super().__init__(code="TRANSCRIPTION_ERROR", message=message, status_code=500)


class TranslationError(AppError):
    """Raised when text translation fails."""

    def __init__(self, message: str) -> None:
        super().__init__(code="TRANSLATION_ERROR", message=message, status_code=500)


class TTSError(AppError):
    """Raised when speech synthesis fails."""

    def __init__(self, message: str) -> None:
        super().__init__(code="TTS_ERROR", message=message, status_code=500)


class SyncError(AppError):
    """Raised when audio synchronization fails."""

    def __init__(self, message: str) -> None:
        super().__init__(code="SYNC_ERROR", message=message, status_code=500)


class MergeError(AppError):
    """Raised when merging dubbed audio and source video fails."""

    def __init__(self, message: str) -> None:
        super().__init__(code="MERGE_ERROR", message=message, status_code=500)


def _error_response(code: str, message: str, status_code: int) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message}},
    )


def register_exception_handlers(app: FastAPI) -> None:
    """Register global FastAPI exception handlers returning structured JSON errors."""

    @app.exception_handler(AppError)
    async def handle_app_error(_request: Request, exc: AppError) -> JSONResponse:
        logger.warning("Application error [%s]: %s", exc.code, exc.message)
        return _error_response(exc.code, exc.message, exc.status_code)

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
        details = "; ".join(
            f"{'.'.join(str(part) for part in err.get('loc', []))}: {err.get('msg', 'invalid')}"
            for err in exc.errors()
        )
        return _error_response("VALIDATION_ERROR", details or "Invalid request.", 422)

    @app.exception_handler(HTTPException)
    async def handle_http_exception(_request: Request, exc: HTTPException) -> JSONResponse:
        return _error_response("HTTP_ERROR", str(exc.detail), exc.status_code)

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_request: Request, _exc: Exception) -> JSONResponse:
        logger.exception("Unhandled server exception")
        return _error_response(
            "INTERNAL_ERROR",
            "An unexpected internal error occurred.",
            500,
        )

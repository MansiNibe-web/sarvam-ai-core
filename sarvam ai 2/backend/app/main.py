from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1 import languages, outputs, projects, upload
from app.core.config import Settings, get_settings
from app.core.database import init_db
from app.core.errors import register_exception_handlers
from app.core.logging import configure_logging, get_logger
from app.utils.media_utils import is_ffmpeg_available

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Initialize logging, storage directories, and database schema on startup."""
    settings = get_settings()
    configure_logging(settings.LOG_LEVEL)
    settings.ensure_storage_dirs()
    init_db()
    logger.info("Application startup complete (env=%s)", settings.APP_ENV)
    yield


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = get_settings()
    application = FastAPI(
        title=settings.APP_NAME,
        version="0.1.0",
        docs_url="/docs",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    register_exception_handlers(application)

    application.include_router(upload.router, prefix=settings.API_PREFIX)
    application.include_router(projects.router, prefix=settings.API_PREFIX)
    application.include_router(outputs.router, prefix=settings.API_PREFIX)
    application.include_router(languages.router, prefix=settings.API_PREFIX)

    @application.get("/health", tags=["health"])
    def health_check(current_settings: Settings = Depends(get_settings)) -> dict[str, object]:
        """Report service readiness, FFmpeg availability, and compute device."""
        return {
            "status": "ok",
            "ffmpeg": is_ffmpeg_available(current_settings.FFMPEG_PATH),
            "device": current_settings.resolve_device(),
        }

    return application


app = create_app()

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]
STORAGE_SUBDIRS = (
    "uploads",
    "extracted_audio",
    "transcripts",
    "translations",
    "generated_audio",
    "outputs",
)


class Settings(BaseSettings):
    """Application settings loaded from backend/.env and environment variables."""

    model_config = SettingsConfigDict(
        env_file=str(BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str = "AI Video Dubbing PoC"
    APP_ENV: str = "development"
    API_PREFIX: str = "/api/v1"
    CORS_ORIGINS: str = "http://localhost:5173"

    DATABASE_URL: str = "sqlite:///./storage/app.db"
    STORAGE_PATH: str = "./storage"

    MAX_UPLOAD_SIZE_MB: int = 500
    MAX_VIDEO_DURATION_SEC: int = 600
    ALLOWED_VIDEO_EXTENSIONS: str = ".mp4"

    FFMPEG_PATH: str = "ffmpeg"
    FFPROBE_PATH: str = "ffprobe"

    DEVICE: str = "auto"
    WHISPER_MODEL_SIZE: str = "large-v3-turbo"
    WHISPER_COMPUTE_TYPE: str = "auto"

    TRANSLATION_PROVIDER: str = "indictrans2"
    TRANSLATION_DEVICE: str = "auto"

    TTS_PROVIDER: str = "edge_tts"
    TTS_VOICE_HI: str = "hi-IN-SwaraNeural"
    TTS_VOICE_EN: str = "en-US-AriaNeural"

    MAX_SPEEDUP_FACTOR: float = 1.25
    MAX_SLOWDOWN_FACTOR: float = 0.85

    HF_TOKEN: str = ""
    LOG_LEVEL: str = "INFO"

    @property
    def cors_origins_list(self) -> list[str]:
        """Parse comma-separated CORS origins into a clean list."""
        return [origin.strip() for origin in self.CORS_ORIGINS.split(",") if origin.strip()]

    @property
    def allowed_video_extensions_set(self) -> set[str]:
        """Return normalized lowercase allowed video file extensions."""
        extensions: set[str] = set()
        for raw_ext in self.ALLOWED_VIDEO_EXTENSIONS.split(","):
            ext = raw_ext.strip().lower()
            if not ext:
                continue
            if not ext.startswith("."):
                ext = f".{ext}"
            extensions.add(ext)
        return extensions

    @property
    def max_upload_size_bytes(self) -> int:
        """Return maximum upload size in bytes."""
        return self.MAX_UPLOAD_SIZE_MB * 1024 * 1024

    def storage_root(self) -> Path:
        """Resolve STORAGE_PATH as an absolute pathlib.Path anchored at backend/."""
        raw_path = Path(self.STORAGE_PATH)
        if raw_path.is_absolute():
            return raw_path
        return (BACKEND_DIR / raw_path).resolve()

    def get_storage_dir(self, kind: str, project_id: str | None = None, create: bool = True) -> Path:
        """Resolve a storage subfolder (optionally scoped to a project_id)."""
        target = self.storage_root() / kind
        if project_id:
            target = target / project_id
        if create:
            target.mkdir(parents=True, exist_ok=True)
        return target

    def ensure_storage_dirs(self) -> None:
        """Create the root storage directory and all standard subfolders."""
        root = self.storage_root()
        root.mkdir(parents=True, exist_ok=True)
        for subdir in STORAGE_SUBDIRS:
            (root / subdir).mkdir(parents=True, exist_ok=True)

    def resolved_database_url(self) -> str:
        """Resolve relative SQLite database URLs against the backend directory."""
        prefix = "sqlite:///./"
        if self.DATABASE_URL.startswith(prefix):
            rel_path = self.DATABASE_URL[len(prefix):]
            abs_path = (BACKEND_DIR / rel_path).resolve()
            abs_path.parent.mkdir(parents=True, exist_ok=True)
            return f"sqlite:///{abs_path.as_posix()}"
        return self.DATABASE_URL

    def resolve_device(self) -> str:
        """Resolve compute device ('cuda' or 'cpu'), auto-detecting CUDA when set to 'auto'."""
        configured = self.DEVICE.strip().lower()
        if configured in {"cuda", "cpu"}:
            return configured
        try:
            import torch  # type: ignore[import-not-found]

            if torch.cuda.is_available():
                return "cuda"
        except Exception:
            pass
        return "cpu"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()

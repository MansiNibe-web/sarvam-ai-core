import subprocess
import sys
from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.core.config import Settings, get_settings  # noqa: E402
from app.core.database import Base, create_db_engine, get_db  # noqa: E402
from app.main import create_app  # noqa: E402


@pytest.fixture(scope="session")
def sample_mp4(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Generate a tiny 3-second MP4 (testsrc video + sine audio) using FFmpeg."""
    out_dir = tmp_path_factory.mktemp("media")
    out_path = out_dir / "sample.mp4"
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc=duration=3:size=320x240:rate=24",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=3",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(out_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, shell=False, check=False)
    if result.returncode != 0 or not out_path.exists():
        pytest.fail(f"Failed to generate sample test MP4 with ffmpeg: {result.stderr}")
    return out_path


@pytest.fixture(scope="session")
def video_only_mp4(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Generate a tiny 3-second MP4 with no audio stream using FFmpeg."""
    out_dir = tmp_path_factory.mktemp("media_no_audio")
    out_path = out_dir / "no_audio.mp4"
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc=duration=3:size=320x240:rate=24",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(out_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, shell=False, check=False)
    if result.returncode != 0 or not out_path.exists():
        pytest.fail(f"Failed to generate video-only test MP4 with ffmpeg: {result.stderr}")
    return out_path


@pytest.fixture()
def test_settings(tmp_path: Path) -> Settings:
    """Return isolated Settings pointing to a temporary storage dir and SQLite DB."""
    storage_dir = tmp_path / "storage"
    db_path = tmp_path / "test.db"
    settings = Settings(
        STORAGE_PATH=str(storage_dir),
        DATABASE_URL=f"sqlite:///{db_path.as_posix()}",
        MAX_UPLOAD_SIZE_MB=50,
        MAX_VIDEO_DURATION_SEC=600,
    )
    settings.ensure_storage_dirs()
    return settings


@pytest.fixture()
def db_session(test_settings: Settings) -> Generator[Session, None, None]:
    """Create an isolated SQLite database session per test."""
    from app.models import dubbing_job, output_file, project  # noqa: F401

    engine = create_db_engine(test_settings.resolved_database_url())
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, class_=Session)
    session = TestingSessionLocal()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


@pytest.fixture()
def client(test_settings: Settings, db_session: Session) -> Generator[TestClient, None, None]:
    """Provide an httpx-backed FastAPI TestClient wired to isolated test dependencies."""
    app = create_app()

    def _override_get_settings() -> Settings:
        return test_settings

    def _override_get_db() -> Generator[Session, None, None]:
        yield db_session

    app.dependency_overrides[get_settings] = _override_get_settings
    app.dependency_overrides[get_db] = _override_get_db

    with TestClient(app) as test_client:
        yield test_client

import shutil
import uuid
from pathlib import Path

from fastapi import UploadFile

from app.core.config import STORAGE_SUBDIRS, Settings
from app.core.errors import MediaValidationError


def generate_project_id() -> str:
    """Generate a unique short project identifier like 'proj_1a2b3c4d'."""
    return f"proj_{uuid.uuid4().hex[:8]}"


def extract_safe_extension(filename: str | None) -> str:
    """Return the normalized lowercase file extension from a client filename."""
    if not filename:
        return ""
    return Path(filename).suffix.lower().strip()


def get_project_storage_dir(
    settings: Settings,
    kind: str,
    project_id: str,
    create: bool = True,
) -> Path:
    """Build storage/<kind>/<project_id> path and optionally create it."""
    return settings.get_storage_dir(kind=kind, project_id=project_id, create=create)


async def save_upload_file_chunked(
    upload_file: UploadFile,
    dest_dir: Path,
    max_size_bytes: int,
    extension: str,
    chunk_size: int = 1024 * 1024,
) -> tuple[Path, int]:
    """Stream an UploadFile to disk using a UUID filename, enforcing max size."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    safe_name = f"{uuid.uuid4().hex}{extension}"
    dest_path = dest_dir / safe_name

    total_bytes = 0
    try:
        with dest_path.open("wb") as out_file:
            while True:
                chunk = await upload_file.read(chunk_size)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_size_bytes:
                    raise MediaValidationError(
                        f"File exceeds maximum allowed size of {max_size_bytes // (1024 * 1024)} MB.",
                        status_code=413,
                        code="FILE_TOO_LARGE",
                    )
                out_file.write(chunk)
    except Exception:
        dest_path.unlink(missing_ok=True)
        raise

    if total_bytes == 0:
        dest_path.unlink(missing_ok=True)
        raise MediaValidationError("Uploaded file is empty.")

    return dest_path, total_bytes


def delete_project_files(settings: Settings, project_id: str) -> None:
    """Delete all stored directories and files belonging to a project."""
    for kind in STORAGE_SUBDIRS:
        project_dir = settings.get_storage_dir(kind=kind, project_id=project_id, create=False)
        if project_dir.exists():
            shutil.rmtree(project_dir, ignore_errors=False)

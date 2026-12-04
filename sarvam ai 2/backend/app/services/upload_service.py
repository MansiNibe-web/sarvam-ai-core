from pathlib import Path

from fastapi import UploadFile
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.errors import MediaValidationError
from app.core.languages import validate_source_language
from app.core.logging import get_logger, log_context
from app.models.project import Project
from app.utils.file_utils import (
    delete_project_files,
    extract_safe_extension,
    generate_project_id,
    get_project_storage_dir,
    save_upload_file_chunked,
)
from app.utils.media_utils import probe_media

logger = get_logger(__name__)


async def handle_video_upload(
    file: UploadFile,
    source_language: str,
    db: Session,
    settings: Settings,
) -> Project:
    """Validate, store, probe, and persist a newly uploaded source video."""
    validated_source_lang = validate_source_language(source_language)

    original_filename = Path(file.filename or "upload").name
    ext = extract_safe_extension(original_filename)
    if ext not in settings.allowed_video_extensions_set:
        allowed = ", ".join(sorted(settings.allowed_video_extensions_set))
        raise MediaValidationError(
            f"Unsupported file extension '{ext or 'none'}'. Allowed extensions: {allowed}."
        )

    project_id = generate_project_id()
    upload_dir = get_project_storage_dir(settings, "uploads", project_id, create=True)

    with log_context(project_id=project_id, step="upload"):
        saved_path: Path | None = None
        try:
            saved_path, file_size_bytes = await save_upload_file_chunked(
                upload_file=file,
                dest_dir=upload_dir,
                max_size_bytes=settings.max_upload_size_bytes,
                extension=ext,
            )

            media_info = probe_media(
                file_path=saved_path,
                ffprobe_path=settings.FFPROBE_PATH,
                max_duration_sec=settings.MAX_VIDEO_DURATION_SEC,
                require_video=True,
                require_audio=True,
            )
            assert media_info.video is not None
            assert media_info.audio is not None

            project = Project(
                project_id=project_id,
                original_filename=original_filename,
                original_file_path=str(saved_path),
                source_language=validated_source_lang,
                duration_sec=media_info.duration_sec,
                width=media_info.video.width,
                height=media_info.video.height,
                fps=media_info.video.fps,
                has_audio=True,
                file_size_bytes=file_size_bytes,
                status="uploaded",
            )
            db.add(project)
            db.commit()
            db.refresh(project)

            logger.info(
                "Uploaded and validated video '%s' (%.2fs, %dx%d, %d bytes)",
                original_filename,
                project.duration_sec,
                project.width,
                project.height,
                project.file_size_bytes,
            )
            return project
        except Exception:
            db.rollback()
            delete_project_files(settings, project_id)
            raise

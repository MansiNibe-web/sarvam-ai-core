from collections.abc import Iterator
from pathlib import Path

from fastapi import APIRouter, Depends, Header, Response, status
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.core.config import Settings, get_settings
from app.core.database import get_db
from app.core.errors import MediaValidationError, ProjectNotFoundError
from app.models.project import Project
from app.schemas.project import ProjectResponse
from app.utils.file_utils import delete_project_files

router = APIRouter(prefix="/projects", tags=["projects"])

_STREAM_CHUNK_SIZE = 256 * 1024


def _get_project_or_404(project_id: str, db: Session) -> Project:
    stmt = (
        select(Project)
        .options(selectinload(Project.jobs), selectinload(Project.outputs))
        .where(Project.project_id == project_id)
    )
    project = db.scalar(stmt)
    if project is None:
        raise ProjectNotFoundError(project_id)
    return project


def _parse_range_header(range_header: str, file_size: int) -> tuple[int, int] | None:
    if not range_header.startswith("bytes="):
        return None
    spec = range_header[6:].strip()
    if "," in spec or "-" not in spec:
        return None

    start_str, end_str = spec.split("-", 1)
    if not start_str and not end_str:
        return None

    try:
        if not start_str:
            suffix_len = int(end_str)
            if suffix_len <= 0:
                return None
            start = max(0, file_size - suffix_len)
            end = file_size - 1
        else:
            start = int(start_str)
            end = int(end_str) if end_str else file_size - 1
    except ValueError:
        return None

    if start < 0 or start >= file_size or end < start:
        return None

    end = min(end, file_size - 1)
    return start, end


def _iter_file_range(path: Path, start: int, end: int) -> Iterator[bytes]:
    remaining = end - start + 1
    with path.open("rb") as handle:
        handle.seek(start)
        while remaining > 0:
            chunk = handle.read(min(_STREAM_CHUNK_SIZE, remaining))
            if not chunk:
                break
            remaining -= len(chunk)
            yield chunk


@router.get("", response_model=list[ProjectResponse])
def list_projects(db: Session = Depends(get_db)) -> list[ProjectResponse]:
    """List all dubbing projects ordered newest first."""
    stmt = (
        select(Project)
        .options(selectinload(Project.jobs), selectinload(Project.outputs))
        .order_by(Project.created_at.desc(), Project.id.desc())
    )
    projects = list(db.scalars(stmt).all())
    return [ProjectResponse.model_validate(project) for project in projects]


@router.get("/{project_id}", response_model=ProjectResponse)
def get_project(project_id: str, db: Session = Depends(get_db)) -> ProjectResponse:
    """Retrieve a single project along with its jobs and output files."""
    project = _get_project_or_404(project_id, db)
    return ProjectResponse.model_validate(project)


@router.get("/{project_id}/video")
def stream_project_video(
    project_id: str,
    range_header: str | None = Header(default=None, alias="Range"),
    db: Session = Depends(get_db),
) -> Response:
    """Stream the original uploaded video with HTTP byte-range support."""
    project = _get_project_or_404(project_id, db)
    video_path = Path(project.original_file_path)
    if not video_path.exists() or not video_path.is_file():
        raise MediaValidationError(
            f"Original video file for project '{project_id}' is missing on disk.",
            status_code=404,
            code="FILE_NOT_FOUND",
        )

    file_size = video_path.stat().st_size
    base_headers = {
        "Accept-Ranges": "bytes",
        "Content-Disposition": f'inline; filename="{project.original_filename}"',
    }

    if range_header:
        byte_range = _parse_range_header(range_header, file_size)
        if byte_range is None:
            return Response(
                status_code=status.HTTP_416_REQUESTED_RANGE_NOT_SATISFIABLE,
                headers={"Content-Range": f"bytes */{file_size}"},
            )
        start, end = byte_range
        content_length = end - start + 1
        headers = {
            **base_headers,
            "Content-Range": f"bytes {start}-{end}/{file_size}",
            "Content-Length": str(content_length),
        }
        return StreamingResponse(
            _iter_file_range(video_path, start, end),
            status_code=status.HTTP_206_PARTIAL_CONTENT,
            media_type="video/mp4",
            headers=headers,
        )

    headers = {
        **base_headers,
        "Content-Length": str(file_size),
    }
    return StreamingResponse(
        _iter_file_range(video_path, 0, file_size - 1),
        status_code=status.HTTP_200_OK,
        media_type="video/mp4",
        headers=headers,
    )


@router.delete("/{project_id}")
def delete_project(
    project_id: str,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> dict[str, str]:
    """Delete a project, its database child records, and all stored files."""
    project = _get_project_or_404(project_id, db)
    db.delete(project)
    db.commit()
    delete_project_files(settings, project_id)
    return {"status": "deleted", "project_id": project_id}

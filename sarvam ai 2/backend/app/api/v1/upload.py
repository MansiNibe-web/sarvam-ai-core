from fastapi import APIRouter, Depends, File, Form, UploadFile, status
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.database import get_db
from app.schemas.project import UploadResponse
from app.services.upload_service import handle_video_upload

router = APIRouter(prefix="/videos", tags=["videos"])


@router.post("/upload", response_model=UploadResponse, status_code=status.HTTP_201_CREATED)
async def upload_video(
    file: UploadFile = File(...),
    source_language: str = Form("mr"),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> UploadResponse:
    """Upload a source video, validate it via ffprobe, and create a project."""
    project = await handle_video_upload(
        file=file,
        source_language=source_language,
        db=db,
        settings=settings,
    )
    return UploadResponse(
        project_id=project.project_id,
        filename=project.original_filename,
        duration=project.duration_sec,
        resolution=f"{project.width}x{project.height}",
        source_language=project.source_language,
        status=project.status,
    )

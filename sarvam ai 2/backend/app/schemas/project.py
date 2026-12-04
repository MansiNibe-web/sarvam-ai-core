from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.job import DubbingJobResponse, JobStatusSummary
from app.schemas.output import OutputFileResponse


class UploadResponse(BaseModel):
    """Response returned immediately after a valid video upload."""

    project_id: str
    filename: str
    duration: float
    resolution: str
    source_language: str
    status: str


class DubRequest(BaseModel):
    """Request payload to start dubbing a project into target languages."""

    source_language: str = "mr"
    target_languages: list[str] = Field(min_length=1)


class ProjectResponse(BaseModel):
    """Full project details including associated jobs and generated outputs."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    project_id: str
    original_filename: str
    source_language: str
    duration_sec: float
    width: int
    height: int
    fps: float
    has_audio: bool
    file_size_bytes: int
    status: str
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime
    jobs: list[DubbingJobResponse] = []
    outputs: list[OutputFileResponse] = []


class ProjectStatusResponse(BaseModel):
    """Status polling response aggregating project and per-language job state."""

    project_id: str
    status: str
    error_message: str | None = None
    jobs: list[JobStatusSummary] = []

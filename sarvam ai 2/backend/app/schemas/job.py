from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class DubbingJobResponse(BaseModel):
    """Detailed representation of a per-language dubbing job."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    project_id: str
    target_language: str
    status: str
    current_step: str | None = None
    progress: int = Field(ge=0, le=100)
    error_message: str | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None
    created_at: datetime


class JobStatusSummary(BaseModel):
    """Compact status payload for polling per-language job progress."""

    model_config = ConfigDict(from_attributes=True)

    target_language: str
    status: str
    current_step: str | None = None
    progress: int = Field(ge=0, le=100)
    error_message: str | None = None

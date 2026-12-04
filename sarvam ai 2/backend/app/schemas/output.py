from datetime import datetime

from pydantic import BaseModel, ConfigDict


class OutputFileResponse(BaseModel):
    """Metadata for a generated dubbed output MP4."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    project_id: str
    target_language: str
    file_size_bytes: int
    duration_sec: float
    created_at: datetime

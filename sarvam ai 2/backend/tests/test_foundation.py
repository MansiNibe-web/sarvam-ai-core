from pathlib import Path

import soundfile as sf
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.models.dubbing_job import DubbingJob
from app.models.project import Project
from app.services.audio_service import extract_audio
from app.services.video_service import merge_audio_video
from app.utils.media_utils import probe_media


def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["ffmpeg"] is True
    assert data["device"] in {"cuda", "cpu"}


def test_languages_endpoint(client: TestClient) -> None:
    response = client.get("/api/v1/languages")
    assert response.status_code == 200
    items = response.json()
    by_code = {item["code"]: item for item in items}
    assert set(by_code.keys()) >= {"mr", "hi", "en"}
    assert by_code["mr"]["can_be_source"] is True
    assert by_code["mr"]["can_be_target"] is False
    assert by_code["hi"]["can_be_target"] is True
    assert by_code["en"]["can_be_target"] is True


def test_valid_upload_and_project_endpoints(
    client: TestClient,
    sample_mp4: Path,
    test_settings: Settings,
) -> None:
    with sample_mp4.open("rb") as video_file:
        upload_resp = client.post(
            "/api/v1/videos/upload",
            files={"file": ("marathi_clip.mp4", video_file, "video/mp4")},
            data={"source_language": "mr"},
        )

    assert upload_resp.status_code == 201
    uploaded = upload_resp.json()
    assert uploaded["project_id"].startswith("proj_")
    assert uploaded["filename"] == "marathi_clip.mp4"
    assert 2.5 <= uploaded["duration"] <= 3.5
    assert uploaded["resolution"] == "320x240"
    assert uploaded["source_language"] == "mr"
    assert uploaded["status"] == "uploaded"

    project_id = uploaded["project_id"]

    # Stored on disk under storage/uploads/<project_id>/
    upload_dir = test_settings.get_storage_dir("uploads", project_id, create=False)
    stored_files = list(upload_dir.glob("*.mp4"))
    assert len(stored_files) == 1
    assert stored_files[0].name != "marathi_clip.mp4"  # UUID filename

    # List projects (newest first)
    list_resp = client.get("/api/v1/projects")
    assert list_resp.status_code == 200
    projects = list_resp.json()
    assert len(projects) == 1
    assert projects[0]["project_id"] == project_id

    # Project detail
    detail_resp = client.get(f"/api/v1/projects/{project_id}")
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["project_id"] == project_id
    assert detail["has_audio"] is True
    assert detail["jobs"] == []
    assert detail["outputs"] == []

    # Video streaming (full + Range)
    full_video_resp = client.get(f"/api/v1/projects/{project_id}/video")
    assert full_video_resp.status_code == 200
    assert full_video_resp.headers["accept-ranges"] == "bytes"
    assert len(full_video_resp.content) == stored_files[0].stat().st_size

    range_resp = client.get(
        f"/api/v1/projects/{project_id}/video",
        headers={"Range": "bytes=0-511"},
    )
    assert range_resp.status_code == 206
    assert range_resp.headers["content-range"].startswith("bytes 0-511/")
    assert len(range_resp.content) == 512


def test_reject_text_file_renamed_mp4(
    client: TestClient,
    test_settings: Settings,
) -> None:
    response = client.post(
        "/api/v1/videos/upload",
        files={"file": ("fake.mp4", b"this is plain text pretending to be mp4", "video/mp4")},
    )
    assert response.status_code == 400
    body = response.json()
    assert body["error"]["code"] == "MEDIA_VALIDATION_ERROR"

    uploads_root = test_settings.get_storage_dir("uploads", create=False)
    assert list(uploads_root.rglob("*.mp4")) == []


def test_reject_video_without_audio(
    client: TestClient,
    video_only_mp4: Path,
    test_settings: Settings,
) -> None:
    with video_only_mp4.open("rb") as video_file:
        response = client.post(
            "/api/v1/videos/upload",
            files={"file": ("silent.mp4", video_file, "video/mp4")},
        )
    assert response.status_code == 400
    body = response.json()
    assert body["error"]["code"] == "MEDIA_VALIDATION_ERROR"
    assert "audio" in body["error"]["message"].lower()

    uploads_root = test_settings.get_storage_dir("uploads", create=False)
    assert list(uploads_root.rglob("*.mp4")) == []


def test_reject_oversized_upload(
    client: TestClient,
    test_settings: Settings,
) -> None:
    test_settings.MAX_UPLOAD_SIZE_MB = 1
    oversized_bytes = b"0" * (1024 * 1024 + 4096)

    response = client.post(
        "/api/v1/videos/upload",
        files={"file": ("huge.mp4", oversized_bytes, "video/mp4")},
    )
    assert response.status_code == 413
    body = response.json()
    assert body["error"]["code"] == "FILE_TOO_LARGE"

    uploads_root = test_settings.get_storage_dir("uploads", create=False)
    assert list(uploads_root.rglob("*.mp4")) == []


def test_audio_extraction_yields_16khz_mono_wav(
    sample_mp4: Path,
    tmp_path: Path,
) -> None:
    out_wav = tmp_path / "extracted.wav"
    result_path = extract_audio(sample_mp4, out_wav)
    assert result_path == out_wav
    assert out_wav.exists()

    info = sf.info(str(out_wav))
    assert info.samplerate == 16000
    assert info.channels == 1
    assert info.subtype == "PCM_16"
    assert 2.5 <= info.duration <= 3.5


def test_merge_produces_valid_mp4(
    sample_mp4: Path,
    tmp_path: Path,
) -> None:
    wav_path = tmp_path / "audio.wav"
    extract_audio(sample_mp4, wav_path)

    merged_mp4 = tmp_path / "merged.mp4"
    result_path = merge_audio_video(sample_mp4, wav_path, merged_mp4)
    assert result_path == merged_mp4
    assert merged_mp4.exists()

    src_info = probe_media(sample_mp4)
    out_info = probe_media(merged_mp4)
    assert out_info.video_stream_count == 1
    assert out_info.audio_stream_count == 1
    assert abs(out_info.duration_sec - src_info.duration_sec) <= 0.5


def test_delete_project_removes_db_and_files(
    client: TestClient,
    sample_mp4: Path,
    db_session: Session,
    test_settings: Settings,
) -> None:
    with sample_mp4.open("rb") as video_file:
        upload_resp = client.post(
            "/api/v1/videos/upload",
            files={"file": ("delete_me.mp4", video_file, "video/mp4")},
        )
    assert upload_resp.status_code == 201
    project_id = upload_resp.json()["project_id"]

    # Create a child DubbingJob and an artifact directory to verify cascade + disk cleanup
    job = DubbingJob(project_id=project_id, target_language="hi", status="queued", progress=0)
    db_session.add(job)
    db_session.commit()

    gen_dir = test_settings.get_storage_dir("generated_audio", project_id, create=True)
    (gen_dir / "seg_0001.wav").write_bytes(b"RIFF")

    del_resp = client.delete(f"/api/v1/projects/{project_id}")
    assert del_resp.status_code == 200
    assert del_resp.json() == {"status": "deleted", "project_id": project_id}

    assert client.get(f"/api/v1/projects/{project_id}").status_code == 404
    assert db_session.scalar(select(Project).where(Project.project_id == project_id)) is None
    assert db_session.scalar(select(DubbingJob).where(DubbingJob.project_id == project_id)) is None
    assert not test_settings.get_storage_dir("uploads", project_id, create=False).exists()
    assert not gen_dir.exists()

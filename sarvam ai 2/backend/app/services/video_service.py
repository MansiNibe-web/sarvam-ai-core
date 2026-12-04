import subprocess
from pathlib import Path

from app.core.errors import MergeError
from app.core.logging import get_logger
from app.utils.media_utils import MediaInfo, probe_media, tail_stderr

logger = get_logger(__name__)


def get_media_info(
    file_path: Path,
    ffprobe_path: str = "ffprobe",
    max_duration_sec: int | None = None,
) -> MediaInfo:
    """Return validated media metadata for a video file."""
    return probe_media(
        file_path=file_path,
        ffprobe_path=ffprobe_path,
        max_duration_sec=max_duration_sec,
        require_video=True,
        require_audio=True,
    )


def merge_audio_video(
    video_path: Path,
    audio_path: Path,
    out_mp4: Path,
    ffmpeg_path: str = "ffmpeg",
    ffprobe_path: str = "ffprobe",
) -> Path:
    """Mux source video stream with dubbed audio into a validated MP4."""
    if not video_path.exists():
        raise MergeError(f"Source video file not found: {video_path}")
    if not audio_path.exists():
        raise MergeError(f"Dubbed audio file not found: {audio_path}")

    source_info = probe_media(
        file_path=video_path,
        ffprobe_path=ffprobe_path,
        require_video=True,
        require_audio=False,
    )

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_path,
        "-y",
        "-i",
        str(video_path),
        "-i",
        str(audio_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        str(out_mp4),
    ]

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            shell=False,
            timeout=600,
        )
    except FileNotFoundError as exc:
        raise MergeError(f"FFmpeg executable not found at '{ffmpeg_path}'.") from exc
    except subprocess.SubprocessError as exc:
        raise MergeError(f"Video merge failed: {exc}") from exc

    if result.returncode != 0:
        detail = tail_stderr(result.stderr)
        raise MergeError(f"FFmpeg merge failed: {detail}")

    out_info = probe_media(
        file_path=out_mp4,
        ffprobe_path=ffprobe_path,
        require_video=True,
        require_audio=True,
    )
    if out_info.video_stream_count != 1 or out_info.audio_stream_count != 1:
        raise MergeError(
            f"Merged output has unexpected stream counts "
            f"(video={out_info.video_stream_count}, audio={out_info.audio_stream_count})."
        )

    duration_diff = abs(out_info.duration_sec - source_info.duration_sec)
    if duration_diff > 0.5:
        raise MergeError(
            f"Merged output duration ({out_info.duration_sec:.2f}s) differs from source "
            f"({source_info.duration_sec:.2f}s) by {duration_diff:.2f}s (> 0.5s)."
        )

    logger.info("Merged dubbed video %s (%.2fs)", out_mp4.name, out_info.duration_sec)
    return out_mp4

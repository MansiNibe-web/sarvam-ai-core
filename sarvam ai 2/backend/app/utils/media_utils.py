import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.core.errors import MediaValidationError

SUPPORTED_VIDEO_CODECS = frozenset({"h264", "hevc", "vp8", "vp9", "av1", "mpeg4"})
SUPPORTED_AUDIO_CODECS = frozenset(
    {
        "aac",
        "mp3",
        "opus",
        "vorbis",
        "pcm_s16le",
        "pcm_s24le",
        "pcm_f32le",
        "flac",
        "ac3",
        "eac3",
    }
)


@dataclass(frozen=True)
class VideoStreamInfo:
    """Normalized metadata for the primary video stream."""

    codec: str
    width: int
    height: int
    fps: float


@dataclass(frozen=True)
class AudioStreamInfo:
    """Normalized metadata for the primary audio stream."""

    codec: str
    sample_rate: int
    channels: int


@dataclass(frozen=True)
class MediaInfo:
    """Validated media metadata extracted via ffprobe."""

    duration_sec: float
    video: VideoStreamInfo | None
    audio: AudioStreamInfo | None
    video_stream_count: int
    audio_stream_count: int


def _parse_fps(raw_rate: str | None) -> float:
    if not raw_rate or raw_rate == "0/0":
        return 0.0
    if "/" in raw_rate:
        num_str, den_str = raw_rate.split("/", 1)
        try:
            num = float(num_str)
            den = float(den_str)
            return round(num / den, 4) if den > 0 else 0.0
        except ValueError:
            return 0.0
    try:
        return float(raw_rate)
    except ValueError:
        return 0.0


def tail_stderr(stderr: str, max_lines: int = 10) -> str:
    """Return the last non-empty lines of stderr for concise error messages."""
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    if not lines:
        return "No stderr output."
    return " | ".join(lines[-max_lines:])


def is_ffmpeg_available(ffmpeg_path: str = "ffmpeg") -> bool:
    """Check whether the configured FFmpeg binary is runnable."""
    try:
        result = subprocess.run(
            [ffmpeg_path, "-version"],
            capture_output=True,
            text=True,
            shell=False,
            timeout=10,
        )
        return result.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _run_ffprobe(file_path: Path, ffprobe_path: str) -> dict[str, Any]:
    if not file_path.exists() or not file_path.is_file():
        raise MediaValidationError(f"Media file does not exist: {file_path.name}")

    try:
        result = subprocess.run(
            [
                ffprobe_path,
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                str(file_path),
            ],
            capture_output=True,
            text=True,
            shell=False,
            timeout=30,
        )
    except FileNotFoundError as exc:
        raise MediaValidationError(f"ffprobe executable not found at '{ffprobe_path}'.", status_code=500) from exc
    except subprocess.SubprocessError as exc:
        raise MediaValidationError(f"Failed to inspect media file: {exc}") from exc

    if result.returncode != 0 or not result.stdout.strip():
        raise MediaValidationError("Uploaded file is not a valid media file.")

    try:
        payload: dict[str, Any] = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise MediaValidationError("Uploaded file produced unreadable media metadata.") from exc

    if not payload.get("streams") or not payload.get("format"):
        raise MediaValidationError("Uploaded file does not contain valid media streams.")

    return payload


def probe_media(
    file_path: Path,
    ffprobe_path: str = "ffprobe",
    max_duration_sec: int | None = None,
    require_video: bool = True,
    require_audio: bool = True,
) -> MediaInfo:
    """Inspect a media file with ffprobe and validate streams, codecs, and duration."""
    payload = _run_ffprobe(file_path, ffprobe_path)
    streams: list[dict[str, Any]] = payload.get("streams", [])
    fmt: dict[str, Any] = payload.get("format", {})

    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]

    if require_video and not video_streams:
        raise MediaValidationError("Media file has no video stream.")
    if require_audio and not audio_streams:
        raise MediaValidationError("Media file has no audio stream.")

    raw_duration = fmt.get("duration")
    if raw_duration is None and video_streams:
        raw_duration = video_streams[0].get("duration")
    if raw_duration is None and audio_streams:
        raw_duration = audio_streams[0].get("duration")

    try:
        duration_sec = float(raw_duration)
    except (TypeError, ValueError) as exc:
        raise MediaValidationError("Could not determine media duration.") from exc

    if duration_sec <= 0:
        raise MediaValidationError("Media duration must be greater than zero.")
    if max_duration_sec is not None and duration_sec > max_duration_sec:
        raise MediaValidationError(
            f"Video duration ({duration_sec:.1f}s) exceeds maximum allowed duration of {max_duration_sec}s."
        )

    video_info: VideoStreamInfo | None = None
    if video_streams:
        v0 = video_streams[0]
        v_codec = str(v0.get("codec_name") or "").lower()
        if v_codec not in SUPPORTED_VIDEO_CODECS:
            raise MediaValidationError(f"Unsupported video codec '{v_codec or 'unknown'}'.")
        width = int(v0.get("width") or 0)
        height = int(v0.get("height") or 0)
        if width <= 0 or height <= 0:
            raise MediaValidationError("Video stream has invalid dimensions.")
        fps = _parse_fps(v0.get("avg_frame_rate") or v0.get("r_frame_rate"))
        video_info = VideoStreamInfo(codec=v_codec, width=width, height=height, fps=fps)

    audio_info: AudioStreamInfo | None = None
    if audio_streams:
        a0 = audio_streams[0]
        a_codec = str(a0.get("codec_name") or "").lower()
        if a_codec not in SUPPORTED_AUDIO_CODECS:
            raise MediaValidationError(f"Unsupported audio codec '{a_codec or 'unknown'}'.")
        sample_rate = int(a0.get("sample_rate") or 0)
        channels = int(a0.get("channels") or 0)
        if sample_rate <= 0 or channels <= 0:
            raise MediaValidationError("Audio stream has invalid sample rate or channel count.")
        audio_info = AudioStreamInfo(codec=a_codec, sample_rate=sample_rate, channels=channels)

    return MediaInfo(
        duration_sec=duration_sec,
        video=video_info,
        audio=audio_info,
        video_stream_count=len(video_streams),
        audio_stream_count=len(audio_streams),
    )

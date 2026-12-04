import subprocess
from pathlib import Path

from app.core.errors import AudioExtractionError
from app.core.logging import get_logger
from app.utils.media_utils import tail_stderr

logger = get_logger(__name__)


def extract_audio(video_path: Path, out_wav: Path, ffmpeg_path: str = "ffmpeg") -> Path:
    """Extract mono 16 kHz PCM WAV audio from a video file using FFmpeg."""
    if not video_path.exists():
        raise AudioExtractionError(f"Source video file not found: {video_path}")

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_path,
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(out_wav),
    ]

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            shell=False,
            timeout=300,
        )
    except FileNotFoundError as exc:
        raise AudioExtractionError(f"FFmpeg executable not found at '{ffmpeg_path}'.") from exc
    except subprocess.SubprocessError as exc:
        raise AudioExtractionError(f"Audio extraction failed: {exc}") from exc

    if result.returncode != 0:
        detail = tail_stderr(result.stderr)
        raise AudioExtractionError(f"FFmpeg audio extraction failed: {detail}")

    if not out_wav.exists() or out_wav.stat().st_size == 0:
        raise AudioExtractionError("FFmpeg completed but produced no audio output file.")

    logger.info("Extracted 16kHz mono WAV to %s", out_wav.name)
    return out_wav

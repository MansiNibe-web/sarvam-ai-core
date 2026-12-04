from __future__ import annotations

import subprocess
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import soundfile as sf

from app.core.errors import TTSError
from app.utils.media_utils import tail_stderr

PROJECT_SAMPLE_RATE = 24000
PROJECT_CHANNELS = 1
PROJECT_SUBTYPE = "PCM_16"


class TTSProvider(ABC):
    """Abstract interface for text-to-speech synthesis providers."""

    @abstractmethod
    def synthesize(
        self,
        text: str,
        language: str,
        out_path: Path,
        voice: str | None = None,
    ) -> float:
        """Synthesize text into a mono 24 kHz PCM_16 WAV file and return its duration in seconds."""


def get_wav_duration(wav_path: Path) -> float:
    """Measure WAV file duration in seconds using soundfile."""
    try:
        info = sf.info(str(wav_path))
        return float(info.duration)
    except Exception as exc:
        raise TTSError(f"Failed to read generated WAV file '{wav_path.name}': {exc}") from exc


def write_silence_wav(
    out_path: Path,
    duration_sec: float = 0.25,
    sample_rate: int = PROJECT_SAMPLE_RATE,
) -> float:
    """Write a silent mono PCM_16 WAV file of duration_sec seconds."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    num_samples = max(1, int(round(max(0.05, duration_sec) * sample_rate)))
    silence = np.zeros(num_samples, dtype=np.float32)
    sf.write(str(out_path), silence, sample_rate, subtype=PROJECT_SUBTYPE)
    return float(num_samples / sample_rate)


def normalize_to_canonical_wav(
    src_path: Path,
    out_path: Path,
    ffmpeg_path: str = "ffmpeg",
    sample_rate: int = PROJECT_SAMPLE_RATE,
) -> float:
    """Normalize an audio file (MP3, WAV, etc.) to mono 24 kHz PCM_16 WAV."""
    if not src_path.exists() or src_path.stat().st_size == 0:
        raise TTSError(f"TTS produced an empty intermediate audio file: {src_path}")

    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Fast path for WAV inputs that can be normalized cleanly in Python if needed,
    # while still preferring ffmpeg for compressed formats like MP3.
    if src_path.suffix.lower() == ".wav":
        try:
            data, src_sr = sf.read(str(src_path), dtype="float32", always_2d=True)
            mono = data.mean(axis=1)
            if src_sr != sample_rate:
                import librosa  # type: ignore[import-not-found]

                mono = librosa.resample(mono, orig_sr=src_sr, target_sr=sample_rate)
            sf.write(str(out_path), mono, sample_rate, subtype=PROJECT_SUBTYPE)
            return get_wav_duration(out_path)
        except Exception:
            # Fall back to ffmpeg if soundfile cannot decode the WAV variant.
            pass

    cmd = [
        ffmpeg_path,
        "-y",
        "-i",
        str(src_path),
        "-ac",
        str(PROJECT_CHANNELS),
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        str(out_path),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, shell=False, timeout=120)
    except FileNotFoundError as exc:
        raise TTSError(f"FFmpeg executable not found at '{ffmpeg_path}' for TTS WAV normalization.") from exc
    except subprocess.SubprocessError as exc:
        raise TTSError(f"FFmpeg TTS conversion failed: {exc}") from exc

    if res.returncode != 0 or not out_path.exists() or out_path.stat().st_size == 0:
        raise TTSError(f"FFmpeg TTS conversion failed: {tail_stderr(res.stderr)}")

    return get_wav_duration(out_path)

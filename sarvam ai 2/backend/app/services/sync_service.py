from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from app.core.errors import SyncError
from app.core.logging import get_logger
from app.services.transcription.base import Segment
from app.services.tts.base import PROJECT_SAMPLE_RATE, PROJECT_SUBTYPE

logger = get_logger(__name__)

_GAP_GUARD_SEC = 0.050
_MAX_DELAY_SEC = 1.5
_FADE_SEC = 0.015


@dataclass
class SegmentSyncEntry:
    """Per-segment synchronization metrics recorded in sync_report.json."""

    segment_id: int
    original_start: float
    original_end: float
    placed_start: float
    slot_sec: float
    available_slot_sec: float
    generated_sec: float
    final_sec: float
    stretch_applied: float
    overflow: bool
    overflow_sec: float


def build_atempo_filter_chain(factor: float) -> str:
    """Build a valid ffmpeg atempo filter chain for any positive speed factor.

    FFmpeg's atempo filter traditionally accepts values in [0.5, 2.0], so factors
    outside that range are decomposed into chained filters.
    """
    if factor <= 0:
        raise SyncError(f"Invalid time-stretch factor: {factor}")
    parts: list[str] = []
    remaining = float(factor)
    while remaining > 2.0:
        parts.append("atempo=2.0")
        remaining /= 2.0
    while remaining < 0.5:
        parts.append("atempo=0.5")
        remaining /= 0.5
    parts.append(f"atempo={remaining:.6f}")
    return ",".join(parts)


def _load_mono_audio(wav_path: Path, target_sr: int) -> np.ndarray:
    """Load an audio file as 1D float32 numpy array resampled to target_sr."""
    if not wav_path.exists():
        raise SyncError(f"Segment audio file not found: {wav_path}")
    try:
        data, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    except Exception as exc:
        raise SyncError(f"Failed to read segment audio '{wav_path.name}': {exc}") from exc

    mono = data.mean(axis=1).astype(np.float32)
    if sr != target_sr and len(mono) > 0:
        import librosa  # type: ignore[import-not-found]

        mono = librosa.resample(mono, orig_sr=sr, target_sr=target_sr).astype(np.float32)
    return mono


def _time_stretch_audio(
    audio: np.ndarray,
    sample_rate: int,
    factor: float,
    ffmpeg_path: str = "ffmpeg",
) -> np.ndarray:
    """Pitch-preserving time stretch via ffmpeg atempo, falling back to librosa if ffmpeg is absent."""
    if abs(factor - 1.0) < 1e-3 or len(audio) == 0:
        return audio

    ffmpeg_available = shutil.which(ffmpeg_path) is not None or Path(ffmpeg_path).exists()
    if ffmpeg_available:
        filter_chain = build_atempo_filter_chain(factor)
        with tempfile.TemporaryDirectory(prefix="sync_atempo_") as tmp_dir:
            in_wav = Path(tmp_dir) / "in.wav"
            out_wav = Path(tmp_dir) / "out.wav"
            sf.write(str(in_wav), audio, sample_rate, subtype=PROJECT_SUBTYPE)
            cmd = [
                ffmpeg_path,
                "-y",
                "-i",
                str(in_wav),
                "-filter:a",
                filter_chain,
                "-ac",
                "1",
                "-ar",
                str(sample_rate),
                "-c:a",
                "pcm_s16le",
                str(out_wav),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, shell=False, timeout=120)
            if res.returncode == 0 and out_wav.exists():
                stretched, _ = sf.read(str(out_wav), dtype="float32", always_2d=False)
                return np.asarray(stretched, dtype=np.float32)
            logger.warning("ffmpeg atempo failed; falling back to librosa time_stretch: %s", res.stderr[-300:])

    import librosa  # type: ignore[import-not-found]

    stretched = librosa.effects.time_stretch(audio.astype(np.float32), rate=float(factor))
    return np.asarray(stretched, dtype=np.float32)


def _apply_fades(clip: np.ndarray, sample_rate: int, fade_sec: float = _FADE_SEC) -> np.ndarray:
    """Apply smooth 15 ms linear fade-in and fade-out to avoid boundary clicks."""
    n = len(clip)
    if n < 4:
        return clip
    fade_samples = min(int(round(fade_sec * sample_rate)), n // 4)
    if fade_samples <= 0:
        return clip
    out = clip.copy()
    ramp = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
    out[:fade_samples] *= ramp
    out[-fade_samples:] *= ramp[::-1]
    return out


def _normalize_loudness(track: np.ndarray) -> np.ndarray:
    """Moderately normalize final track loudness while preventing clipping."""
    if len(track) == 0:
        return track
    peak = float(np.max(np.abs(track)))
    if peak < 1e-6:
        return track

    active = track[np.abs(track) > 1e-4]
    rms = float(np.sqrt(np.mean(np.square(active)))) if len(active) > 0 else peak
    target_rms = 0.12  # ~ -18.4 dBFS RMS
    gain = target_rms / max(rms, 1e-6)
    gain = min(gain, 2.5)  # cap boost at ~ +8 dB

    normalized = track * gain
    new_peak = float(np.max(np.abs(normalized)))
    if new_peak > 0.92:
        normalized = normalized * (0.92 / new_peak)
    return normalized.astype(np.float32)


def synchronize_audio(
    segments: list[Segment],
    segment_audio_paths: dict[int, Path],
    video_duration_sec: float,
    out_wav: Path,
    report_path: Path | None = None,
    sample_rate: int = PROJECT_SAMPLE_RATE,
    max_speedup_factor: float = 1.25,
    ffmpeg_path: str = "ffmpeg",
    project_id: str | None = None,
    target_language: str | None = None,
) -> dict[str, Any]:
    """Place, time-stretch, fade, and mix segment WAVs onto the original video timeline."""
    if video_duration_sec <= 0:
        raise SyncError(f"Video duration must be positive, got {video_duration_sec}")
    if max_speedup_factor < 1.0:
        raise SyncError(f"max_speedup_factor must be >= 1.0, got {max_speedup_factor}")

    start_ts = time.perf_counter()
    ordered = sorted(segments, key=lambda s: (s.start, s.end, s.segment_id))
    total_samples = max(1, int(round(video_duration_sec * sample_rate)))
    canvas = np.zeros(total_samples, dtype=np.float32)

    entries: list[SegmentSyncEntry] = []
    prev_placed_end = 0.0

    for idx, seg in enumerate(ordered):
        wav_path = segment_audio_paths.get(seg.segment_id)
        if wav_path is None:
            raise SyncError(f"Missing synthesized WAV path for segment {seg.segment_id}.")

        clip = _load_mono_audio(wav_path, target_sr=sample_rate)
        generated_sec = len(clip) / float(sample_rate)

        orig_start = max(0.0, float(seg.start))
        orig_end = max(orig_start + 0.05, float(seg.end))
        slot_sec = orig_end - orig_start

        # Shift later segments only if necessary, never delaying > 1.5s vs original start.
        if prev_placed_end > orig_start:
            placed_start = min(prev_placed_end, orig_start + _MAX_DELAY_SEC)
        else:
            placed_start = orig_start

        if idx + 1 < len(ordered):
            next_orig_start = max(orig_end, float(ordered[idx + 1].start))
            max_end = max(orig_end, next_orig_start - _GAP_GUARD_SEC)
        else:
            max_end = max(orig_end, float(video_duration_sec))

        available_slot_sec = max(0.05, max_end - placed_start)

        overflow = False
        overflow_sec = 0.0
        stretch_applied = 1.0
        processed_clip = clip

        if generated_sec > available_slot_sec:
            needed_factor = generated_sec / available_slot_sec
            if needed_factor <= max_speedup_factor:
                stretch_applied = needed_factor
            else:
                stretch_applied = max_speedup_factor
                overflow = True

            processed_clip = _time_stretch_audio(
                clip,
                sample_rate=sample_rate,
                factor=stretch_applied,
                ffmpeg_path=ffmpeg_path,
            )

        processed_clip = _apply_fades(processed_clip, sample_rate=sample_rate)
        final_sec = len(processed_clip) / float(sample_rate)
        placed_end = placed_start + final_sec

        if overflow or placed_end > max_end + 1e-3:
            overflow_sec = max(0.0, round(placed_end - max_end, 4))
            if overflow_sec > 0.0:
                overflow = True

        start_sample = int(round(placed_start * sample_rate))
        if start_sample < total_samples and len(processed_clip) > 0:
            writable = min(len(processed_clip), total_samples - start_sample)
            canvas[start_sample : start_sample + writable] += processed_clip[:writable]

        prev_placed_end = max(prev_placed_end, placed_end)

        entries.append(
            SegmentSyncEntry(
                segment_id=seg.segment_id,
                original_start=round(orig_start, 3),
                original_end=round(orig_end, 3),
                placed_start=round(placed_start, 3),
                slot_sec=round(slot_sec, 4),
                available_slot_sec=round(available_slot_sec, 4),
                generated_sec=round(generated_sec, 4),
                final_sec=round(final_sec, 4),
                stretch_applied=round(stretch_applied, 4),
                overflow=overflow,
                overflow_sec=round(overflow_sec, 4),
            )
        )

    final_track = _normalize_loudness(canvas)
    # Guarantee exact output length equal to video_duration_sec * sample_rate
    if len(final_track) > total_samples:
        final_track = final_track[:total_samples]
    elif len(final_track) < total_samples:
        final_track = np.pad(final_track, (0, total_samples - len(final_track)))

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), final_track, sample_rate, subtype=PROJECT_SUBTYPE)

    avg_stretch = (
        round(sum(e.stretch_applied for e in entries) / len(entries), 4) if entries else 1.0
    )
    overflow_count = sum(1 for e in entries if e.overflow)

    report: dict[str, Any] = {
        "project_id": project_id,
        "target_language": target_language,
        "video_duration_sec": round(float(video_duration_sec), 4),
        "output_duration_sec": round(len(final_track) / float(sample_rate), 4),
        "sample_rate": sample_rate,
        "max_speedup_factor": max_speedup_factor,
        "num_segments": len(entries),
        "avg_stretch": avg_stretch,
        "overflow_count": overflow_count,
        "segments": [asdict(e) for e in entries],
    }

    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    duration_ms = round((time.perf_counter() - start_ts) * 1000, 2)
    logger.info(
        "Synchronized %d segments (avg_stretch=%.3f, overflow=%d) -> %s",
        len(entries),
        avg_stretch,
        overflow_count,
        out_wav.name,
        extra={"duration_ms": duration_ms},
    )
    return report

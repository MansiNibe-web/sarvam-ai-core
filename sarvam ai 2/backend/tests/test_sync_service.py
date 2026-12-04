from pathlib import Path

import numpy as np
import soundfile as sf

from app.services.sync_service import build_atempo_filter_chain, synchronize_audio
from app.services.transcription.base import Segment
from app.services.tts.base import PROJECT_SAMPLE_RATE, PROJECT_SUBTYPE


def _write_sine_wav(path: Path, duration_sec: float, freq_hz: float = 440.0, sr: int = PROJECT_SAMPLE_RATE) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    wave = 0.25 * np.sin(2.0 * np.pi * freq_hz * t).astype(np.float32)
    sf.write(str(path), wave, sr, subtype=PROJECT_SUBTYPE)
    return path


def test_atempo_filter_chain_decomposes_out_of_range_factors() -> None:
    assert build_atempo_filter_chain(1.25) == "atempo=1.250000"
    assert build_atempo_filter_chain(2.5) == "atempo=2.0,atempo=1.250000"
    assert build_atempo_filter_chain(0.4) == "atempo=0.5,atempo=0.800000"


def test_sync_service_places_segments_and_matches_video_duration(tmp_path: Path) -> None:
    segments = [
        Segment(segment_id=1, start=1.0, end=2.5, text="First."),
        Segment(segment_id=2, start=4.0, end=5.5, text="Second."),
    ]
    seg_paths = {
        1: _write_sine_wav(tmp_path / "seg_1.wav", 1.2, freq_hz=440.0),
        2: _write_sine_wav(tmp_path / "seg_2.wav", 1.1, freq_hz=660.0),
    }
    out_wav = tmp_path / "dubbed.wav"
    report_path = tmp_path / "sync_report.json"

    report = synchronize_audio(
        segments=segments,
        segment_audio_paths=seg_paths,
        video_duration_sec=7.0,
        out_wav=out_wav,
        report_path=report_path,
        max_speedup_factor=1.25,
    )

    assert out_wav.exists()
    assert report_path.exists()
    info = sf.info(str(out_wav))
    assert info.samplerate == PROJECT_SAMPLE_RATE
    assert info.channels == 1
    assert info.frames == int(round(7.0 * PROJECT_SAMPLE_RATE))

    assert report["num_segments"] == 2
    assert report["overflow_count"] == 0
    assert report["avg_stretch"] == 1.0

    audio, _ = sf.read(str(out_wav), dtype="float32")
    # Region before first segment [0.0, 0.9] should be silent
    assert float(np.max(np.abs(audio[: int(0.9 * PROJECT_SAMPLE_RATE)]))) < 1e-4
    # Region inside first segment [1.1, 2.0] should have non-zero energy
    assert float(np.max(np.abs(audio[int(1.1 * PROJECT_SAMPLE_RATE) : int(2.0 * PROJECT_SAMPLE_RATE)]))) > 0.05
    # Silent gap between segments [2.6, 3.9] should be silent
    assert float(np.max(np.abs(audio[int(2.6 * PROJECT_SAMPLE_RATE) : int(3.9 * PROJECT_SAMPLE_RATE)]))) < 1e-4
    # Region inside second segment [4.1, 5.0] should have energy
    assert float(np.max(np.abs(audio[int(4.1 * PROJECT_SAMPLE_RATE) : int(5.0 * PROJECT_SAMPLE_RATE)]))) > 0.05


def test_sync_service_respects_speedup_cap_flags_overflow_and_caps_delay(tmp_path: Path) -> None:
    # Segment 1 has slot 1.0s (available_slot = 1.45s before seg 2 at 2.5s - 50ms)
    # Generated audio is 4.0s -> needs ~2.76x, must be capped at 1.25x -> ~3.2s -> overflows!
    # Segment 2 starts at 2.5s; prev ends at 1.0 + 3.2 = 4.2s, so seg 2 delay must be capped at 2.5 + 1.5 = 4.0s.
    segments = [
        Segment(segment_id=1, start=1.0, end=2.0, text="Very long segment."),
        Segment(segment_id=2, start=2.5, end=4.0, text="Following segment."),
    ]
    seg_paths = {
        1: _write_sine_wav(tmp_path / "seg_1.wav", 4.0, freq_hz=440.0),
        2: _write_sine_wav(tmp_path / "seg_2.wav", 1.0, freq_hz=550.0),
    }
    out_wav = tmp_path / "dubbed_overflow.wav"
    report_path = tmp_path / "sync_report.json"

    report = synchronize_audio(
        segments=segments,
        segment_audio_paths=seg_paths,
        video_duration_sec=8.0,
        out_wav=out_wav,
        report_path=report_path,
        max_speedup_factor=1.25,
    )

    info = sf.info(str(out_wav))
    assert info.frames == int(round(8.0 * PROJECT_SAMPLE_RATE))

    assert report["overflow_count"] >= 1
    seg1_report = report["segments"][0]
    seg2_report = report["segments"][1]

    assert seg1_report["stretch_applied"] == 1.25
    assert seg1_report["overflow"] is True
    assert seg1_report["overflow_sec"] > 0.5

    # Delay on segment 2 must NEVER exceed 1.5s vs original start (2.5 + 1.5 = 4.0)
    assert seg2_report["placed_start"] <= seg2_report["original_start"] + 1.5 + 1e-4
    assert seg2_report["stretch_applied"] <= 1.25

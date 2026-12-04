"""Standalone test script for IndicConformer transcription using IndicConformerTranscriber.

Usage:
    python backend/scripts/test_indicconformer.py <audio_or_video> --lang mr
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.core.config import Settings  # noqa: E402
from app.services.transcription.base import save_segments_json  # noqa: E402
from app.services.transcription.indicconformer_impl import IndicConformerTranscriber  # noqa: E402


def _extract_wav_if_needed(input_path: Path, tmp_dir: Path, ffmpeg_path: str) -> Path:
    """Extract 16 kHz mono PCM WAV using ffmpeg when input is video or non-16kHz mono audio."""
    if input_path.suffix.lower() == ".wav":
        try:
            with wave.open(str(input_path), "rb") as wf:
                if wf.getnchannels() == 1 and wf.getframerate() == 16000:
                    return input_path
        except Exception:
            pass

    if shutil.which(ffmpeg_path) is None and not Path(ffmpeg_path).exists():
        print(
            "[ERROR] ffmpeg was not found on PATH.\n"
            "Install hint (Windows): winget install Gyan.FFmpeg\n"
            "Then restart your terminal or set FFMPEG_PATH.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    out_wav = tmp_dir / "extracted_16k.wav"
    cmd = [
        ffmpeg_path,
        "-y",
        "-i",
        str(input_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(out_wav),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, shell=False)
    if res.returncode != 0 or not out_wav.exists():
        print(f"[ERROR] ffmpeg failed to extract audio:\n{res.stderr[-800:]}", file=sys.stderr)
        raise SystemExit(1)
    return out_wav


def main() -> int:
    parser = argparse.ArgumentParser(description="Standalone IndicConformer transcription test.")
    parser.add_argument("media_path", type=Path, help="Path to input audio or video file.")
    parser.add_argument("--lang", default="mr", help="Source language code (default: mr).")
    parser.add_argument(
        "--decoding",
        default="ctc",
        choices=["ctc", "rnnt"],
        help="IndicConformer decoding mode (default: ctc).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Device: auto | cuda | cpu (default: auto).",
    )
    parser.add_argument(
        "--model-id",
        default=Settings().INDICCONFORMER_MODEL_ID,
        help="Hugging Face IndicConformer model ID.",
    )
    parser.add_argument(
        "--max-chunk-sec",
        type=float,
        default=20.0,
        help="Maximum VAD speech chunk duration in seconds (default: 20.0).",
    )
    parser.add_argument("--out", type=Path, default=Path("transcript.json"), help="Output JSON path.")
    parser.add_argument("--ffmpeg-path", default="ffmpeg", help="Path to ffmpeg executable.")
    args = parser.parse_args()

    if args.max_chunk_sec <= 0:
        print(f"[ERROR] --max-chunk-sec must be > 0 (got {args.max_chunk_sec})", file=sys.stderr)
        return 1

    if not args.media_path.exists():
        print(f"[ERROR] Input file does not exist: {args.media_path}", file=sys.stderr)
        return 1

    settings = Settings(
        DEVICE=args.device,
        INDICCONFORMER_MODEL_ID=args.model_id,
        INDICCONFORMER_DECODING=args.decoding,
        INDICCONFORMER_MAX_CHUNK_SEC=args.max_chunk_sec,
    )
    transcriber = IndicConformerTranscriber(settings=settings)

    start_time = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="indicconformer_test_") as tmp_dir_str:
        wav_path = _extract_wav_if_needed(args.media_path, Path(tmp_dir_str), args.ffmpeg_path)
        segments = transcriber.transcribe(wav_path, language=args.lang)

    elapsed = time.perf_counter() - start_time
    for seg in segments:
        print(f"[{seg.segment_id:03d}] {seg.start:7.2f}s -> {seg.end:7.2f}s | {seg.text}")

    save_segments_json(
        segments,
        args.out,
        metadata={
            "provider": "indicconformer",
            "model": settings.INDICCONFORMER_MODEL_ID,
            "language": args.lang,
            "decoding": settings.INDICCONFORMER_DECODING,
            "device": transcriber.last_device,
            "num_chunks": transcriber.last_chunk_count,
            "elapsed_sec": round(elapsed, 3),
        },
    )

    print("-" * 60)
    print(f"Chunks   : {transcriber.last_chunk_count}")
    print(f"Segments : {len(segments)}")
    print(f"Device   : {transcriber.last_device}")
    print(f"Decoding : {settings.INDICCONFORMER_DECODING}")
    print(f"Elapsed  : {elapsed:.2f}s")
    print(f"Output   : {args.out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

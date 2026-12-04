"""Standalone test script for faster-whisper transcription.

Usage:
    python backend/scripts/test_whisper.py <audio_or_video> --lang mr
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def _resolve_device(requested: str) -> tuple[str, str]:
    req = requested.strip().lower()
    if req == "auto":
        try:
            import torch  # type: ignore[import-not-found]

            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"
    elif req in {"cuda", "cpu"}:
        device = req
    else:
        raise ValueError(f"Unsupported device '{requested}'. Choose auto, cuda, or cpu.")

    compute_type = "float16" if device == "cuda" else "int8"
    return device, compute_type


def _extract_wav_if_needed(input_path: Path, tmp_dir: Path, ffmpeg_path: str) -> Path:
    """Extract 16 kHz mono PCM WAV using ffmpeg when input is a video or non-WAV audio."""
    if input_path.suffix.lower() == ".wav":
        # Check if already 16kHz mono using wave stdlib when possible
        try:
            import wave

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
        sys.exit(1)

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
        sys.exit(1)
    return out_wav


def main() -> int:
    parser = argparse.ArgumentParser(description="Standalone faster-whisper transcription test.")
    parser.add_argument("media_path", type=Path, help="Path to input audio or video file.")
    parser.add_argument("--lang", default="mr", help="Source language code (default: mr).")
    parser.add_argument("--model-size", default="small", help="Whisper model size (default: small).")
    parser.add_argument("--device", default="auto", help="Device: auto | cuda | cpu (default: auto).")
    parser.add_argument("--out", type=Path, default=Path("transcript.json"), help="Output JSON path.")
    parser.add_argument("--ffmpeg-path", default="ffmpeg", help="Path to ffmpeg executable.")
    parser.add_argument("--beam-size", type=int, default=5, help="Beam search width (default: 5).")
    parser.add_argument("--no-vad", action="store_true", help="Disable Silero VAD filtering.")
    parser.add_argument(
        "--condition-on-previous-text",
        action="store_true",
        help="Enable conditioning on previous segment text.",
    )
    args = parser.parse_args()

    if args.beam_size < 1:
        print(f"[ERROR] --beam-size must be >= 1 (got {args.beam_size})", file=sys.stderr)
        return 1

    if not args.media_path.exists():
        print(f"[ERROR] Input file does not exist: {args.media_path}", file=sys.stderr)
        return 1

    try:
        from faster_whisper import WhisperModel  # type: ignore[import-not-found]
    except ImportError as exc:
        print(
            f"[ERROR] Missing dependency: {exc}\n"
            "Install hint:\n"
            "  pip install faster-whisper\n"
            "  # Plus PyTorch (CPU or CUDA):\n"
            "  pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu\n"
            "  # Or see backend/requirements-ai.txt and docs/setup.md",
            file=sys.stderr,
        )
        return 1

    device, compute_type = _resolve_device(args.device)
    print(f"Loading faster-whisper model='{args.model_size}' device='{device}' compute_type='{compute_type}'...")

    start_time = time.perf_counter()
    try:
        model = WhisperModel(args.model_size, device=device, compute_type=compute_type)
    except Exception as exc:
        print(
            f"[ERROR] Failed to load faster-whisper model '{args.model_size}': {exc}\n"
            "Hints:\n"
            "  - Ensure internet access on first run to download CTranslate2 weights from Hugging Face.\n"
            "  - If CUDA initialization failed (cublas/cudnn), retry with --device cpu.",
            file=sys.stderr,
        )
        return 1

    with tempfile.TemporaryDirectory(prefix="whisper_test_") as tmp_dir_str:
        wav_path = _extract_wav_if_needed(args.media_path, Path(tmp_dir_str), args.ffmpeg_path)
        segments_iter, info = model.transcribe(
            str(wav_path),
            language=args.lang,
            task="transcribe",
            vad_filter=not args.no_vad,
            beam_size=args.beam_size,
            condition_on_previous_text=args.condition_on_previous_text,
        )

        segments = []
        for idx, seg in enumerate(segments_iter, start=1):
            text = (seg.text or "").strip()
            item = {
                "segment_id": idx,
                "start": round(float(seg.start), 3),
                "end": round(float(seg.end), 3),
                "text": text,
            }
            segments.append(item)
            print(f"[{item['segment_id']:03d}] {item['start']:7.2f}s -> {item['end']:7.2f}s | {item['text']}")

    elapsed = time.perf_counter() - start_time
    payload = {
        "language": args.lang,
        "detected_language": getattr(info, "language", args.lang),
        "model_size": args.model_size,
        "device": device,
        "compute_type": compute_type,
        "beam_size": args.beam_size,
        "vad_filter": not args.no_vad,
        "condition_on_previous_text": args.condition_on_previous_text,
        "elapsed_sec": round(elapsed, 3),
        "segments": segments,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("-" * 60)
    print(f"Segments : {len(segments)}")
    print(f"Device   : {device} ({compute_type})")
    print(
        f"Decoding : beam_size={args.beam_size}, vad_filter={not args.no_vad}, "
        f"condition_on_previous_text={args.condition_on_previous_text}"
    )
    print(f"Elapsed  : {elapsed:.2f}s")
    print(f"Output   : {args.out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

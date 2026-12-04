"""Compare IndicConformer and faster-whisper transcriptions on the same input.

Usage:
    python backend/scripts/compare_transcribers.py <audio_or_video> --lang mr
    python backend/scripts/compare_transcribers.py <audio_or_video> --lang mr --reference ref.txt
"""

from __future__ import annotations

import argparse
import re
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
from app.services.transcription.faster_whisper_impl import FasterWhisperTranscriber  # noqa: E402
from app.services.transcription.indicconformer_impl import (  # noqa: E402
    IndicConformerTranscriber,
    unload_indicconformer_models,
)

_WHITESPACE_RE = re.compile(r"\s+")


def _tokenize(text: str) -> list[str]:
    cleaned = _WHITESPACE_RE.sub(" ", (text or "").strip())
    return [
        tok.strip(".,!?;:\"'`()[]{}।॥-").lower()
        for tok in cleaned.split()
        if tok.strip(".,!?;:\"'`()[]{}।॥-")
    ]


def word_overlap_similarity(text_a: str, text_b: str) -> float:
    """Return Jaccard word-overlap similarity in [0.0, 1.0]."""
    set_a = set(_tokenize(text_a))
    set_b = set(_tokenize(text_b))
    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / float(len(set_a | set_b))


def compute_wer(reference: str, hypothesis: str) -> float:
    """Compute Word Error Rate using Levenshtein edit distance over word tokens."""
    ref_words = _tokenize(reference)
    hyp_words = _tokenize(hypothesis)
    if not ref_words:
        return 0.0 if not hyp_words else 1.0

    prev_row = list(range(len(hyp_words) + 1))
    for i, ref_word in enumerate(ref_words, start=1):
        curr_row = [i]
        for j, hyp_word in enumerate(hyp_words, start=1):
            cost = 0 if ref_word == hyp_word else 1
            curr_row.append(
                min(
                    curr_row[j - 1] + 1,
                    prev_row[j] + 1,
                    prev_row[j - 1] + cost,
                )
            )
        prev_row = curr_row
    return prev_row[-1] / float(len(ref_words))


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
            "[ERROR] ffmpeg was not found on PATH. Install FFmpeg or pass --ffmpeg-path.",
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
    parser = argparse.ArgumentParser(description="Compare IndicConformer and faster-whisper transcriptions.")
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
    parser.add_argument("--reference", type=Path, default=None, help="Optional reference transcript .txt for WER.")
    parser.add_argument("--ffmpeg-path", default="ffmpeg", help="Path to ffmpeg executable.")
    args = parser.parse_args()

    if not args.media_path.exists():
        print(f"[ERROR] Input file does not exist: {args.media_path}", file=sys.stderr)
        return 1

    reference_text: str | None = None
    if args.reference is not None:
        if not args.reference.exists():
            print(f"[ERROR] Reference file does not exist: {args.reference}", file=sys.stderr)
            return 1
        reference_text = args.reference.read_text(encoding="utf-8").strip()

    settings = Settings(
        DEVICE=args.device,
        INDICCONFORMER_DECODING=args.decoding,
    )

    with tempfile.TemporaryDirectory(prefix="compare_stt_") as tmp_dir_str:
        wav_path = _extract_wav_if_needed(args.media_path, Path(tmp_dir_str), args.ffmpeg_path)

        ic_transcriber = IndicConformerTranscriber(settings=settings)
        t0 = time.perf_counter()
        ic_segments = ic_transcriber.transcribe(wav_path, language=args.lang)
        ic_elapsed = time.perf_counter() - t0
        unload_indicconformer_models()

        wh_transcriber = FasterWhisperTranscriber(settings=settings)
        t1 = time.perf_counter()
        wh_segments = wh_transcriber.transcribe(wav_path, language=args.lang)
        wh_elapsed = time.perf_counter() - t1

    ic_text = " ".join(seg.text.strip() for seg in ic_segments if seg.text.strip())
    wh_text = " ".join(seg.text.strip() for seg in wh_segments if seg.text.strip())
    overlap = word_overlap_similarity(ic_text, wh_text)

    print("=" * 80)
    print(f"Input: {args.media_path} | Language: {args.lang} | Device: {settings.resolve_device()}")
    print("=" * 80)

    print(
        f"\n[IndicConformer ({settings.INDICCONFORMER_DECODING})] "
        f"chunks={ic_transcriber.last_chunk_count}, segments={len(ic_segments)}, time={ic_elapsed:.2f}s"
    )
    for seg in ic_segments:
        print(f"  [{seg.segment_id:03d}] {seg.start:6.2f}s -> {seg.end:6.2f}s | {seg.text}")

    print(
        f"\n[Whisper ({settings.WHISPER_MODEL_SIZE})] "
        f"segments={len(wh_segments)}, time={wh_elapsed:.2f}s"
    )
    for seg in wh_segments:
        print(f"  [{seg.segment_id:03d}] {seg.start:6.2f}s -> {seg.end:6.2f}s | {seg.text}")

    print("\n" + "-" * 80)
    print("Side-by-Side Full Text")
    print("-" * 80)
    print(f"IndicConformer : {ic_text}")
    print(f"Whisper        : {wh_text}")
    print(f"Word Overlap   : {overlap:.3f}")

    if reference_text is not None:
        ic_wer = compute_wer(reference_text, ic_text)
        wh_wer = compute_wer(reference_text, wh_text)
        print(f"IndicConformer WER : {ic_wer:.3f}")
        print(f"Whisper WER        : {wh_wer:.3f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Standalone test script for TTS synthesis (edge-tts default, plus indic_parler and xtts).

Usage:
    python backend/scripts/test_tts.py "नमस्ते, यह एक परीक्षण है।" --lang hi --out out.wav
    python backend/scripts/test_tts.py "Hello, this is a test." --lang en --out out.wav
"""

from __future__ import annotations

import argparse
import asyncio
import shutil
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

DEFAULT_VOICES = {
    "hi": "hi-IN-SwaraNeural",
    "en": "en-US-AriaNeural",
}
TARGET_SAMPLE_RATE = 24000


def _wav_duration(wav_path: Path) -> tuple[float, int, int]:
    try:
        import soundfile as sf  # type: ignore[import-not-found]

        info = sf.info(str(wav_path))
        return float(info.duration), int(info.samplerate), int(info.channels)
    except ImportError:
        with wave.open(str(wav_path), "rb") as wf:
            frames = wf.getnframes()
            sr = wf.getframerate()
            ch = wf.getnchannels()
            return frames / float(sr), sr, ch


def _convert_to_canonical_wav(src_audio: Path, out_wav: Path, ffmpeg_path: str) -> None:
    if shutil.which(ffmpeg_path) is None and not Path(ffmpeg_path).exists():
        print(
            "[ERROR] ffmpeg is required to convert TTS output to 24kHz mono WAV.\n"
            "Install hint (Windows): winget install Gyan.FFmpeg",
            file=sys.stderr,
        )
        sys.exit(1)

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_path,
        "-y",
        "-i",
        str(src_audio),
        "-ac",
        "1",
        "-ar",
        str(TARGET_SAMPLE_RATE),
        "-c:a",
        "pcm_s16le",
        str(out_wav),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, shell=False)
    if res.returncode != 0 or not out_wav.exists():
        print(f"[ERROR] ffmpeg conversion failed:\n{res.stderr[-800:]}", file=sys.stderr)
        sys.exit(1)


def _synth_edge_tts(text: str, lang: str, voice: str | None, out_wav: Path, ffmpeg_path: str) -> None:
    try:
        import edge_tts  # type: ignore[import-not-found]
    except ImportError as exc:
        print(
            f"[ERROR] Missing dependency: {exc}\n"
            "Install hint: pip install edge-tts",
            file=sys.stderr,
        )
        sys.exit(1)

    selected_voice = voice or DEFAULT_VOICES[lang]

    async def _run() -> None:
        with tempfile.TemporaryDirectory(prefix="edge_tts_test_") as tmp_dir:
            mp3_path = Path(tmp_dir) / "raw.mp3"
            comm = edge_tts.Communicate(text=text, voice=selected_voice)
            await comm.save(str(mp3_path))
            _convert_to_canonical_wav(mp3_path, out_wav, ffmpeg_path)

    asyncio.run(_run())


def _synth_indic_parler(text: str, out_wav: Path, ffmpeg_path: str) -> None:
    try:
        import soundfile as sf  # type: ignore[import-not-found]
        import torch  # type: ignore[import-not-found]
        from parler_tts import ParlerTTSForConditionalGeneration  # type: ignore[import-not-found]
        from transformers import AutoTokenizer  # type: ignore[import-not-found]
    except ImportError as exc:
        print(
            f"[ERROR] Missing dependency for Indic Parler-TTS: {exc}\n"
            "Install hint:\n"
            "  pip install transformers accelerate soundfile torch\n"
            "  pip install git+https://github.com/huggingface/parler-tts.git",
            file=sys.stderr,
        )
        sys.exit(1)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_id = "ai4bharat/indic-parler-tts"
    model = ParlerTTSForConditionalGeneration.from_pretrained(model_id).to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    desc_tokenizer = AutoTokenizer.from_pretrained(model.config.text_encoder._name_or_path)

    description = "A clear, natural speaker delivers studio-quality speech with moderate pace and no background noise."
    input_ids = tokenizer(text, return_tensors="pt").input_ids.to(device)
    desc_ids = desc_tokenizer(description, return_tensors="pt").input_ids.to(device)

    with torch.no_grad():
        generation = model.generate(input_ids=desc_ids, prompt_input_ids=input_ids)

    audio = generation.cpu().numpy().squeeze()
    with tempfile.TemporaryDirectory(prefix="parler_test_") as tmp_dir:
        raw_wav = Path(tmp_dir) / "raw.wav"
        sf.write(str(raw_wav), audio, int(model.config.sampling_rate))
        _convert_to_canonical_wav(raw_wav, out_wav, ffmpeg_path)


def _synth_xtts(text: str, lang: str, out_wav: Path, ffmpeg_path: str) -> None:
    print(
        "[WARNING] Coqui XTTS-v2 weights are licensed under the NON-COMMERCIAL CPML.\n"
        "Verify licensing before any commercial use.",
        file=sys.stderr,
    )
    try:
        import torch  # type: ignore[import-not-found]
        from TTS.api import TTS  # type: ignore[import-not-found]
    except ImportError as exc:
        print(
            f"[ERROR] Missing dependency for XTTS: {exc}\n"
            "Install hint: pip install coqui-tts",
            file=sys.stderr,
        )
        sys.exit(1)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
    speaker = tts.speakers[0] if getattr(tts, "speakers", None) else "Claribel Dervla"

    with tempfile.TemporaryDirectory(prefix="xtts_test_") as tmp_dir:
        raw_wav = Path(tmp_dir) / "raw.wav"
        tts.tts_to_file(text=text, speaker=speaker, language=lang, file_path=str(raw_wav))
        _convert_to_canonical_wav(raw_wav, out_wav, ffmpeg_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Standalone TTS synthesis test.")
    parser.add_argument("text", help="Text to synthesize.")
    parser.add_argument("--lang", required=True, choices=["hi", "en"], help="Language: hi or en.")
    parser.add_argument("--out", type=Path, default=Path("out.wav"), help="Output WAV path.")
    parser.add_argument(
        "--provider",
        default="edge_tts",
        choices=["edge_tts", "indic_parler", "xtts"],
        help="TTS provider (default: edge_tts).",
    )
    parser.add_argument("--voice", default=None, help="Optional voice override.")
    parser.add_argument("--ffmpeg-path", default="ffmpeg", help="Path to ffmpeg executable.")
    args = parser.parse_args()

    start_time = time.perf_counter()
    if args.provider == "edge_tts":
        _synth_edge_tts(args.text, args.lang, args.voice, args.out, args.ffmpeg_path)
    elif args.provider == "indic_parler":
        _synth_indic_parler(args.text, args.out, args.ffmpeg_path)
    elif args.provider == "xtts":
        _synth_xtts(args.text, args.lang, args.out, args.ffmpeg_path)

    duration, sr, ch = _wav_duration(args.out)
    elapsed = time.perf_counter() - start_time

    print("-" * 60)
    print(f"Provider   : {args.provider}")
    print(f"Language   : {args.lang}")
    print(f"Duration   : {duration:.3f}s")
    print(f"Format     : {sr} Hz, {ch} ch")
    print(f"Elapsed    : {elapsed:.2f}s")
    print(f"Output     : {args.out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import soundfile as sf

from app.core.config import Settings, get_settings
from app.core.errors import TTSError, UnsupportedLanguageError
from app.core.logging import get_logger
from app.services.tts.base import (
    TTSProvider,
    normalize_to_canonical_wav,
    write_silence_wav,
)
from app.utils.text_utils import clean_tts_text

logger = get_logger(__name__)

MODEL_ID = "ai4bharat/indic-parler-tts"

DEFAULT_DESCRIPTIONS: dict[str, str] = {
    "hi": (
        "A clear, natural Hindi speaker delivers studio-quality speech with moderate pace, "
        "expressive tone, and almost no background noise."
    ),
    "en": (
        "A clear, natural Indian English speaker delivers studio-quality speech with moderate pace, "
        "steady pitch, and almost no background noise."
    ),
}


@dataclass
class _ParlerBundle:
    device: str
    model: Any
    tokenizer: Any
    description_tokenizer: Any


_PARLER_CACHE: dict[str, _ParlerBundle] = {}
_PARLER_LOCK = threading.Lock()


def _get_parler_bundle(device: str, hf_token: str | None) -> _ParlerBundle:
    with _PARLER_LOCK:
        cached = _PARLER_CACHE.get(device)
        if cached is not None:
            return cached

        try:
            from parler_tts import ParlerTTSForConditionalGeneration  # type: ignore[import-not-found]
            from transformers import AutoTokenizer  # type: ignore[import-not-found]
        except ImportError as exc:
            raise TTSError(
                "Indic Parler-TTS dependencies (transformers, parler-tts) are not installed. "
                "See docs/setup.md for installation instructions."
            ) from exc

        token = hf_token.strip() if hf_token and hf_token.strip() else None
        if device == "cpu":
            logger.warning(
                "Indic Parler-TTS is running on CPU; NVIDIA CUDA GPU is strongly recommended for acceptable speed."
            )

        try:
            logger.info(
                "Loading Indic Parler-TTS model '%s' (device=%s)",
                MODEL_ID,
                device,
                extra={"model": MODEL_ID},
            )
            model = ParlerTTSForConditionalGeneration.from_pretrained(MODEL_ID, token=token).to(device)
            model.eval()
            tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=token)
            description_tokenizer = AutoTokenizer.from_pretrained(
                model.config.text_encoder._name_or_path,
                token=token,
            )
        except Exception as exc:
            raise TTSError(f"Failed to load Indic Parler-TTS model '{MODEL_ID}': {exc}") from exc

        bundle = _ParlerBundle(
            device=device,
            model=model,
            tokenizer=tokenizer,
            description_tokenizer=description_tokenizer,
        )
        _PARLER_CACHE[device] = bundle
        return bundle


class IndicParlerTTSProvider(TTSProvider):
    """TTS provider backed by AI4Bharat Indic Parler-TTS (NVIDIA CUDA GPU recommended)."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def synthesize(
        self,
        text: str,
        language: str,
        out_path: Path,
        voice: str | None = None,
    ) -> float:
        lang = language.strip().lower()
        if lang not in {"hi", "en"}:
            raise UnsupportedLanguageError(f"Indic Parler-TTS PoC config supports 'hi' and 'en', got '{language}'.")

        cleaned = clean_tts_text(text, language=lang)
        if not cleaned:
            return write_silence_wav(out_path, duration_sec=0.25)

        try:
            import torch  # type: ignore[import-not-found]
        except ImportError as exc:
            raise TTSError("PyTorch is required for Indic Parler-TTS.") from exc

        device = self.settings.resolve_device()
        bundle = _get_parler_bundle(device=device, hf_token=self.settings.HF_TOKEN)
        description = voice or DEFAULT_DESCRIPTIONS[lang]

        start_ts = time.perf_counter()
        try:
            prompt_ids = bundle.tokenizer(cleaned, return_tensors="pt").input_ids.to(device)
            desc_ids = bundle.description_tokenizer(description, return_tensors="pt").input_ids.to(device)

            with torch.no_grad():
                generation = bundle.model.generate(
                    input_ids=desc_ids,
                    prompt_input_ids=prompt_ids,
                )

            audio = generation.cpu().numpy().squeeze()
            sample_rate = int(getattr(bundle.model.config, "sampling_rate", 44100))

            with tempfile.TemporaryDirectory(prefix="indic_parler_") as tmp_dir:
                raw_wav = Path(tmp_dir) / "raw.wav"
                sf.write(str(raw_wav), audio, sample_rate)
                duration = normalize_to_canonical_wav(
                    raw_wav,
                    out_path,
                    ffmpeg_path=self.settings.FFMPEG_PATH,
                )
        except TTSError:
            raise
        except Exception as exc:
            raise TTSError(f"Indic Parler-TTS synthesis failed: {exc}") from exc

        duration_ms = round((time.perf_counter() - start_ts) * 1000, 2)
        logger.debug(
            "Synthesized Indic Parler-TTS segment %s (%.2fs)",
            out_path.name,
            duration,
            extra={"duration_ms": duration_ms, "model": MODEL_ID},
        )
        return duration

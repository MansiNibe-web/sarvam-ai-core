"""Coqui XTTS-v2 TTS provider.

WARNING — NON-COMMERCIAL WEIGHTS LICENSE (CPML):
Coqui XTTS-v2 weights are distributed under the Coqui Public Model License (CPML),
which restricts use to NON-COMMERCIAL purposes only. You MUST verify licensing and
compliance before using XTTS-v2 in any commercial product or revenue-generating workflow.
"""

from __future__ import annotations

import tempfile
import threading
import time
from pathlib import Path
from typing import Any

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

XTTS_MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"

_XTTS_CACHE: dict[str, Any] = {}
_XTTS_LOCK = threading.Lock()


def _get_xtts_model(device: str) -> Any:
    """Lazy-load Coqui XTTS-v2 model singleton.

    WARNING: XTTS-v2 weights are NON-COMMERCIAL (CPML) and must be verified before any commercial use.
    """
    with _XTTS_LOCK:
        cached = _XTTS_CACHE.get(device)
        if cached is not None:
            return cached

        try:
            from TTS.api import TTS  # type: ignore[import-not-found]
        except ImportError as exc:
            raise TTSError(
                "coqui-tts is not installed. Install optional XTTS dependencies via: pip install coqui-tts"
            ) from exc

        logger.warning(
            "Loading Coqui XTTS-v2 (NON-COMMERCIAL CPML weights license — verify before commercial use).",
            extra={"model": XTTS_MODEL_NAME},
        )
        try:
            model = TTS(XTTS_MODEL_NAME).to(device)
        except Exception as exc:
            raise TTSError(f"Failed to load Coqui XTTS-v2 model: {exc}") from exc

        _XTTS_CACHE[device] = model
        return model


class XTTSProvider(TTSProvider):
    """Coqui XTTS-v2 TTS provider using a default built-in speaker for Phase 1.

    IMPORTANT: XTTS-v2 weights are NON-COMMERCIAL (CPML) and must be verified before any commercial use.
    """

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
            raise UnsupportedLanguageError(f"XTTS-v2 Phase 1 supports 'hi' and 'en', got '{language}'.")

        cleaned = clean_tts_text(text, language=lang)
        if not cleaned:
            return write_silence_wav(out_path, duration_sec=0.25)

        device = self.settings.resolve_device()
        tts = _get_xtts_model(device=device)

        speakers = getattr(tts, "speakers", None) or []
        selected_speaker = voice or (speakers[0] if speakers else "Claribel Dervla")

        start_ts = time.perf_counter()
        try:
            with tempfile.TemporaryDirectory(prefix="xtts_") as tmp_dir:
                raw_wav = Path(tmp_dir) / "raw.wav"
                tts.tts_to_file(
                    text=cleaned,
                    speaker=selected_speaker,
                    language=lang,
                    file_path=str(raw_wav),
                )
                duration = normalize_to_canonical_wav(
                    raw_wav,
                    out_path,
                    ffmpeg_path=self.settings.FFMPEG_PATH,
                )
        except TTSError:
            raise
        except Exception as exc:
            raise TTSError(f"Coqui XTTS-v2 synthesis failed: {exc}") from exc

        duration_ms = round((time.perf_counter() - start_ts) * 1000, 2)
        logger.debug(
            "Synthesized XTTS-v2 segment %s (%.2fs)",
            out_path.name,
            duration,
            extra={"duration_ms": duration_ms, "model": XTTS_MODEL_NAME},
        )
        return duration

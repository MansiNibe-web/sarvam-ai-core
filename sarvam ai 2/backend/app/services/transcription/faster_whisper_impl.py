from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

from app.core.config import Settings, get_settings
from app.core.errors import TranscriptionError
from app.core.logging import get_logger
from app.services.transcription.base import (
    Segment,
    Transcriber,
    postprocess_segments,
    save_segments_json,
)

logger = get_logger(__name__)

_MODEL_CACHE: dict[tuple[str, str, str], Any] = {}
_MODEL_LOCK = threading.Lock()


def _resolve_compute_type(configured: str, device: str) -> str:
    value = configured.strip().lower()
    if value and value != "auto":
        return value
    return "float16" if device == "cuda" else "int8"


def _get_whisper_model(model_size: str, device: str, compute_type: str) -> Any:
    """Lazy-load and cache a faster-whisper WhisperModel singleton."""
    cache_key = (model_size, device, compute_type)
    with _MODEL_LOCK:
        cached = _MODEL_CACHE.get(cache_key)
        if cached is not None:
            return cached

        try:
            from faster_whisper import WhisperModel  # type: ignore[import-not-found]
        except ImportError as exc:
            raise TranscriptionError(
                "faster-whisper is not installed. Install AI dependencies from backend/requirements-ai.txt."
            ) from exc

        try:
            logger.info(
                "Loading faster-whisper model '%s' (device=%s, compute_type=%s)",
                model_size,
                device,
                compute_type,
                extra={"model": f"faster-whisper/{model_size}"},
            )
            model = WhisperModel(model_size, device=device, compute_type=compute_type)
        except Exception as exc:
            raise TranscriptionError(f"Failed to load Whisper model '{model_size}': {exc}") from exc

        _MODEL_CACHE[cache_key] = model
        return model


class FasterWhisperTranscriber(Transcriber):
    """Speech-to-text implementation backed by faster-whisper (CTranslate2)."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def transcribe(
        self,
        audio_path: Path,
        language: str = "mr",
        project_id: str | None = None,
    ) -> list[Segment]:
        """Transcribe audio using faster-whisper with forced source language and post-processing."""
        if not audio_path.exists():
            raise TranscriptionError(f"Audio file for transcription not found: {audio_path}")

        device = self.settings.resolve_device()
        compute_type = _resolve_compute_type(self.settings.WHISPER_COMPUTE_TYPE, device)
        model_size = self.settings.WHISPER_MODEL_SIZE
        forced_lang = (language or "").strip() or "mr"
        beam_size = max(1, int(self.settings.WHISPER_BEAM_SIZE))
        vad_filter = bool(self.settings.WHISPER_VAD_FILTER)
        condition_on_previous_text = bool(self.settings.WHISPER_CONDITION_ON_PREVIOUS_TEXT)

        start_ts = time.perf_counter()
        model = _get_whisper_model(model_size=model_size, device=device, compute_type=compute_type)

        try:
            segments_iter, _info = model.transcribe(
                str(audio_path),
                language=forced_lang,
                task="transcribe",
                vad_filter=vad_filter,
                beam_size=beam_size,
                condition_on_previous_text=condition_on_previous_text,
            )
            raw_segments = [
                Segment(
                    segment_id=idx,
                    start=round(float(seg.start), 3),
                    end=round(float(seg.end), 3),
                    text=(seg.text or "").strip(),
                )
                for idx, seg in enumerate(segments_iter, start=1)
            ]
        except TranscriptionError:
            raise
        except Exception as exc:
            raise TranscriptionError(f"Whisper transcription failed: {exc}") from exc

        processed = postprocess_segments(raw_segments)
        duration_ms = round((time.perf_counter() - start_ts) * 1000, 2)

        if project_id:
            transcript_dir = self.settings.get_storage_dir("transcripts", project_id, create=True)
            save_segments_json(
                processed,
                transcript_dir / "transcript.json",
                metadata={
                    "project_id": project_id,
                    "language": forced_lang,
                    "model": f"faster-whisper/{model_size}",
                    "device": device,
                    "compute_type": compute_type,
                    "beam_size": beam_size,
                    "vad_filter": vad_filter,
                    "condition_on_previous_text": condition_on_previous_text,
                },
            )

        logger.info(
            "Transcription produced %d segments (from %d raw)",
            len(processed),
            len(raw_segments),
            extra={
                "duration_ms": duration_ms,
                "model": f"faster-whisper/{model_size}",
                "beam_size": beam_size,
                "vad_filter": vad_filter,
                "condition_on_previous_text": condition_on_previous_text,
            },
        )
        return processed

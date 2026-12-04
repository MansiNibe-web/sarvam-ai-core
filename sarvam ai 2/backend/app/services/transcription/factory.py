from __future__ import annotations

from app.core.config import Settings, get_settings
from app.core.errors import TranscriptionError
from app.services.transcription.base import Transcriber
from app.services.transcription.fallback import FallbackTranscriber
from app.services.transcription.faster_whisper_impl import FasterWhisperTranscriber
from app.services.transcription.indicconformer_impl import (
    IndicConformerTranscriber,
    unload_indicconformer_models,
)

SUPPORTED_PRIMARY_PROVIDERS = frozenset({"indicconformer", "whisper"})
SUPPORTED_FALLBACK_PROVIDERS = frozenset({"whisper", "none"})


def _build_provider(name: str, settings: Settings) -> Transcriber:
    normalized = name.strip().lower()
    if normalized == "indicconformer":
        return IndicConformerTranscriber(settings=settings)
    if normalized == "whisper":
        return FasterWhisperTranscriber(settings=settings)
    raise TranscriptionError(
        f"Unsupported transcription provider '{name}'. "
        f"Supported providers: {', '.join(sorted(SUPPORTED_PRIMARY_PROVIDERS))}."
    )


def get_transcriber(settings: Settings | None = None) -> Transcriber:
    """Instantiate the configured Transcriber, optionally wrapped with fallback."""
    resolved = settings or get_settings()
    primary_name = resolved.TRANSCRIPTION_PRIMARY.strip().lower()
    fallback_name = resolved.TRANSCRIPTION_FALLBACK.strip().lower()

    if primary_name not in SUPPORTED_PRIMARY_PROVIDERS:
        raise TranscriptionError(
            f"Unsupported TRANSCRIPTION_PRIMARY '{resolved.TRANSCRIPTION_PRIMARY}'. "
            "Supported values: indicconformer, whisper."
        )
    if fallback_name not in SUPPORTED_FALLBACK_PROVIDERS:
        raise TranscriptionError(
            f"Unsupported TRANSCRIPTION_FALLBACK '{resolved.TRANSCRIPTION_FALLBACK}'. "
            "Supported values: whisper, none."
        )

    primary = _build_provider(primary_name, resolved)
    if (
        not resolved.ENABLE_TRANSCRIPTION_FALLBACK
        or fallback_name == "none"
        or fallback_name == primary_name
    ):
        return primary

    fallback = _build_provider(fallback_name, resolved)
    primary_model = (
        resolved.INDICCONFORMER_MODEL_ID
        if primary_name == "indicconformer"
        else f"faster-whisper/{resolved.WHISPER_MODEL_SIZE}"
    )
    fallback_model = f"faster-whisper/{resolved.WHISPER_MODEL_SIZE}"
    primary_decoding = (
        resolved.INDICCONFORMER_DECODING.strip().lower()
        if primary_name == "indicconformer"
        else None
    )
    unloader = unload_indicconformer_models if primary_name == "indicconformer" else None

    return FallbackTranscriber(
        primary=primary,
        fallback=fallback,
        primary_name=primary_name,
        fallback_name=fallback_name,
        primary_model=primary_model,
        fallback_model=fallback_model,
        primary_decoding=primary_decoding,
        primary_unloader=unloader,
    )

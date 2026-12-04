from __future__ import annotations

from app.core.config import Settings, get_settings
from app.core.errors import TTSError
from app.services.tts.base import TTSProvider
from app.services.tts.edge_tts_impl import EdgeTTSProvider
from app.services.tts.indic_parler_impl import IndicParlerTTSProvider
from app.services.tts.xtts_impl import XTTSProvider


def get_tts_provider(name: str | None = None, settings: Settings | None = None) -> TTSProvider:
    """Instantiate a configured TTSProvider by name (defaults to settings.TTS_PROVIDER)."""
    resolved_settings = settings or get_settings()
    provider_name = (name or resolved_settings.TTS_PROVIDER).strip().lower()

    if provider_name in {"edge_tts", "edge-tts", "edge"}:
        return EdgeTTSProvider(settings=resolved_settings)
    if provider_name in {"indic_parler", "indic-parler", "indic_parler_tts"}:
        return IndicParlerTTSProvider(settings=resolved_settings)
    if provider_name in {"xtts", "xtts_v2", "coqui_xtts"}:
        return XTTSProvider(settings=resolved_settings)

    raise TTSError(
        f"Unsupported TTS provider '{provider_name}'. Supported providers: edge_tts, indic_parler, xtts."
    )

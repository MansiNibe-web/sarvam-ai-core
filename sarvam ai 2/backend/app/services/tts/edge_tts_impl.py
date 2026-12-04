from __future__ import annotations

import asyncio
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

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


def _run_coro_sync(coro_fn) -> None:
    """Execute an async coroutine cleanly inside a worker thread or existing event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        asyncio.run(coro_fn())
        return

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(lambda: asyncio.run(coro_fn()))
        future.result()


class EdgeTTSProvider(TTSProvider):
    """Default PoC TTS provider using Microsoft Edge neural voices via edge-tts."""

    def __init__(self, settings: Settings | None = None, max_retries: int = 3) -> None:
        self.settings = settings or get_settings()
        self.max_retries = max(1, int(max_retries))

    def _default_voice(self, language: str) -> str:
        lang = language.strip().lower()
        if lang == "hi":
            return self.settings.TTS_VOICE_HI
        if lang == "en":
            return self.settings.TTS_VOICE_EN
        raise UnsupportedLanguageError(f"EdgeTTS does not have a configured voice for language '{language}'.")

    def synthesize(
        self,
        text: str,
        language: str,
        out_path: Path,
        voice: str | None = None,
    ) -> float:
        cleaned = clean_tts_text(text, language=language)
        if not cleaned:
            logger.info("Empty TTS text after cleaning; writing short silence to %s", out_path.name)
            return write_silence_wav(out_path, duration_sec=0.25)

        try:
            import edge_tts  # type: ignore[import-not-found]
        except ImportError as exc:
            raise TTSError("edge-tts is not installed. Run: pip install edge-tts") from exc

        selected_voice = voice or self._default_voice(language)
        last_exc: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            start_ts = time.perf_counter()
            try:
                with tempfile.TemporaryDirectory(prefix="edge_tts_") as tmp_dir:
                    mp3_path = Path(tmp_dir) / "synth.mp3"

                    async def _synth() -> None:
                        communicate = edge_tts.Communicate(text=cleaned, voice=selected_voice)
                        await communicate.save(str(mp3_path))

                    _run_coro_sync(_synth)
                    duration = normalize_to_canonical_wav(
                        mp3_path,
                        out_path,
                        ffmpeg_path=self.settings.FFMPEG_PATH,
                    )
                    duration_ms = round((time.perf_counter() - start_ts) * 1000, 2)
                    logger.debug(
                        "Synthesized edge-tts segment %s (%.2fs)",
                        out_path.name,
                        duration,
                        extra={"duration_ms": duration_ms, "model": f"edge-tts/{selected_voice}"},
                    )
                    return duration
            except Exception as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    backoff = 0.5 * (2 ** (attempt - 1))
                    logger.warning(
                        "edge-tts attempt %d/%d failed (%s); retrying in %.1fs",
                        attempt,
                        self.max_retries,
                        exc,
                        backoff,
                    )
                    time.sleep(backoff)

        raise TTSError(f"edge-tts synthesis failed after {self.max_retries} attempts: {last_exc}")

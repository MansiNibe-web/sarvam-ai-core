from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import soundfile as sf

from app.core.errors import TranscriptionError
from app.core.logging import get_logger
from app.services.transcription.base import Segment, Transcriber

logger = get_logger(__name__)

# Configurable heuristic validation thresholds for validate_transcript().
MIN_DEVANAGARI_ALPHA_RATIO: float = 0.60
MIN_CHARS_PER_SEC: float = 1.0 / 3.0
MAX_CHARS_PER_SEC: float = 25.0
MAX_SINGLE_WORD_RATIO: float = 0.40
MAX_PHRASE_REPEAT_RATIO: float = 0.50
MIN_TOKENS_FOR_REPETITION_CHECK: int = 5
TIMESTAMP_END_TOLERANCE_SEC: float = 1.0

_DEVANAGARI_CHAR_RE = re.compile(r"[\u0900-\u097F]")
_WHITESPACE_RE = re.compile(r"\s+")


def _probe_audio_duration_sec(audio_path: Path) -> float:
    """Return audio duration in seconds, or 0.0 if metadata cannot be read."""
    try:
        info = sf.info(str(audio_path))
        return float(info.duration)
    except Exception:
        return 0.0


def _is_devanagari_language(language: str) -> bool:
    norm = (language or "").strip().lower()
    return norm in {"mr", "mar", "mar_deva", "mr-in", "hi", "hin", "hin_deva", "hi-in"}


def _check_repetition_dominance(tokens: list[str]) -> str | None:
    """Return a failure reason if one word or short phrase dominates the transcript."""
    total_tokens = len(tokens)
    if total_tokens < MIN_TOKENS_FOR_REPETITION_CHECK:
        return None

    word_counts = Counter(tokens)
    top_word, top_count = word_counts.most_common(1)[0]
    top_ratio = top_count / float(total_tokens)
    if top_ratio > MAX_SINGLE_WORD_RATIO:
        return (
            f"Repetition loop detected: token '{top_word}' accounts for "
            f"{top_ratio:.0%} of {total_tokens} tokens (> {MAX_SINGLE_WORD_RATIO:.0%})."
        )

    for phrase_len in (2, 3):
        if total_tokens < phrase_len * 3:
            continue
        ngrams = [tuple(tokens[i : i + phrase_len]) for i in range(total_tokens - phrase_len + 1)]
        top_phrase, phrase_count = Counter(ngrams).most_common(1)[0]
        coverage = (phrase_count * phrase_len) / float(total_tokens)
        if phrase_count >= 3 and coverage > MAX_PHRASE_REPEAT_RATIO:
            return (
                f"Repetition loop detected: phrase '{' '.join(top_phrase)}' covers "
                f"{coverage:.0%} of tokens (> {MAX_PHRASE_REPEAT_RATIO:.0%})."
            )
    return None


def validate_transcript(
    segments: list[Segment],
    audio_duration_sec: float,
    language: str = "mr",
) -> tuple[bool, list[str]]:
    """Run heuristic sanity checks on transcribed segments.

    NOTE: These checks detect technical failure and obvious garbage (empty output,
    wrong script, implausible character rate, repetition loops, broken timestamps);
    they CANNOT detect subtly wrong words or semantic transcription errors.
    """
    reasons: list[str] = []

    non_empty = [seg for seg in segments if (seg.text or "").strip()]
    if not non_empty:
        reasons.append("Transcript contains no non-empty segments.")
        return False, reasons

    # 1. Timestamp monotonicity, positive duration, and bounds check.
    prev_start = -1.0
    prev_end = -1.0
    for idx, seg in enumerate(segments, start=1):
        if seg.start < 0.0:
            reasons.append(f"Segment {idx} has negative start time ({seg.start}s).")
            break
        if seg.end <= seg.start:
            reasons.append(f"Segment {idx} has end <= start ({seg.start}s -> {seg.end}s).")
            break
        if seg.start < prev_start - 1e-6 or seg.start < prev_end - 1e-6:
            reasons.append(
                f"Segment {idx} timestamps are not monotonic "
                f"(start={seg.start}s after previous {prev_start}s -> {prev_end}s)."
            )
            break
        if audio_duration_sec > 0.0 and seg.end > (audio_duration_sec + TIMESTAMP_END_TOLERANCE_SEC):
            reasons.append(
                f"Segment {idx} end ({seg.end}s) exceeds audio duration "
                f"({audio_duration_sec:.2f}s + {TIMESTAMP_END_TOLERANCE_SEC:.1f}s tolerance)."
            )
            break
        prev_start = seg.start
        prev_end = seg.end

    combined_text = " ".join(seg.text.strip() for seg in non_empty)
    compact_chars = _WHITESPACE_RE.sub("", combined_text)
    char_count = len(compact_chars)

    # 2. Script check for Marathi (Devanagari).
    if _is_devanagari_language(language):
        alpha_chars = [ch for ch in compact_chars if ch.isalpha()]
        if not alpha_chars:
            reasons.append("No alphabetic characters found for Devanagari script check.")
        else:
            devanagari_count = sum(1 for ch in alpha_chars if _DEVANAGARI_CHAR_RE.match(ch))
            ratio = devanagari_count / float(len(alpha_chars))
            if ratio < MIN_DEVANAGARI_ALPHA_RATIO:
                reasons.append(
                    f"Devanagari character ratio too low ({ratio:.1%} < {MIN_DEVANAGARI_ALPHA_RATIO:.0%})."
                )

    # 3. Spoken text length plausibility vs speech duration.
    speech_duration_sec = sum(max(0.0, seg.end - seg.start) for seg in non_empty)
    if speech_duration_sec > 0.0:
        min_expected = speech_duration_sec * MIN_CHARS_PER_SEC
        max_expected = max(speech_duration_sec, 0.5) * MAX_CHARS_PER_SEC
        if char_count < min_expected:
            reasons.append(
                f"Spoken text too short ({char_count} chars across {speech_duration_sec:.2f}s speech; "
                f"minimum {min_expected:.1f})."
            )
        if char_count > max_expected:
            reasons.append(
                f"Spoken text implausibly dense ({char_count} chars across {speech_duration_sec:.2f}s speech; "
                f"maximum {max_expected:.1f})."
            )

    # 4. Repetition dominance check.
    tokens = [
        tok.strip(".,!?;:\"'`()[]{}।॥-").lower()
        for tok in _WHITESPACE_RE.split(combined_text.strip())
    ]
    tokens = [tok for tok in tokens if tok]
    rep_reason = _check_repetition_dominance(tokens)
    if rep_reason:
        reasons.append(rep_reason)

    return len(reasons) == 0, reasons


def _extract_provider_meta(
    transcriber: Transcriber,
    default_provider: str,
    default_model: str | None = None,
    default_decoding: str | None = None,
) -> dict[str, Any]:
    raw_meta = getattr(transcriber, "last_metadata", None)
    if isinstance(raw_meta, dict) and raw_meta:
        return {
            "provider": raw_meta.get("provider", default_provider),
            "model": raw_meta.get("model", default_model),
            "decoding": raw_meta.get("decoding", default_decoding),
        }
    return {
        "provider": default_provider,
        "model": default_model,
        "decoding": default_decoding,
    }


def _release_transcriber_memory(
    transcriber: Transcriber,
    unloader: Callable[[], None] | None,
) -> None:
    try:
        if hasattr(transcriber, "unload") and callable(transcriber.unload):
            transcriber.unload()
        if unloader is not None:
            unloader()
    except Exception as exc:
        logger.warning("Failed to release primary transcriber memory: %s", exc)


class FallbackTranscriber(Transcriber):
    """Transcriber wrapper that validates primary output and falls back on failure."""

    def __init__(
        self,
        primary: Transcriber,
        fallback: Transcriber,
        primary_name: str = "indicconformer",
        fallback_name: str = "whisper",
        primary_model: str | None = None,
        fallback_model: str | None = None,
        primary_decoding: str | None = None,
        primary_unloader: Callable[[], None] | None = None,
    ) -> None:
        self.primary = primary
        self.fallback = fallback
        self.primary_name = primary_name
        self.fallback_name = fallback_name
        self.primary_model = primary_model
        self.fallback_model = fallback_model
        self.primary_decoding = primary_decoding
        self.primary_unloader = primary_unloader
        self.last_metadata: dict[str, Any] = {}

    def transcribe(self, audio_path: Path, language: str = "mr") -> list[Segment]:
        """Run primary transcriber, validate output, and fall back to secondary on failure."""
        audio_duration_sec = _probe_audio_duration_sec(audio_path)
        primary_reason: str | None = None

        try:
            segments = self.primary.transcribe(audio_path, language)
            is_valid, reasons = validate_transcript(
                segments,
                audio_duration_sec=audio_duration_sec,
                language=language,
            )
            if is_valid:
                meta = _extract_provider_meta(
                    self.primary,
                    default_provider=self.primary_name,
                    default_model=self.primary_model,
                    default_decoding=self.primary_decoding,
                )
                self.last_metadata = {
                    **meta,
                    "fallback_used": False,
                    "fallback_reason": None,
                }
                return segments

            primary_reason = "; ".join(reasons)
            logger.warning(
                "Primary transcriber '%s' produced invalid transcript (%s); falling back to '%s'",
                self.primary_name,
                primary_reason,
                self.fallback_name,
            )
        except Exception as exc:
            primary_reason = str(exc) or type(exc).__name__
            logger.warning(
                "Primary transcriber '%s' raised %s (%s); falling back to '%s'",
                self.primary_name,
                type(exc).__name__,
                primary_reason,
                self.fallback_name,
            )

        _release_transcriber_memory(self.primary, self.primary_unloader)

        try:
            fb_segments = self.fallback.transcribe(audio_path, language)
            fb_valid, fb_reasons = validate_transcript(
                fb_segments,
                audio_duration_sec=audio_duration_sec,
                language=language,
            )
            if not fb_valid:
                fb_reason = "; ".join(fb_reasons)
                raise TranscriptionError(
                    f"Both primary ({self.primary_name}) and fallback ({self.fallback_name}) "
                    f"transcribers failed. Primary reason: {primary_reason}. "
                    f"Fallback reason: {fb_reason}."
                )
        except TranscriptionError as exc:
            if "Primary reason:" in exc.message and "Fallback reason:" in exc.message:
                raise
            raise TranscriptionError(
                f"Both primary ({self.primary_name}) and fallback ({self.fallback_name}) "
                f"transcribers failed. Primary reason: {primary_reason}. "
                f"Fallback reason: {exc.message}."
            ) from exc
        except Exception as exc:
            raise TranscriptionError(
                f"Both primary ({self.primary_name}) and fallback ({self.fallback_name}) "
                f"transcribers failed. Primary reason: {primary_reason}. "
                f"Fallback reason: {exc}."
            ) from exc

        fb_meta = _extract_provider_meta(
            self.fallback,
            default_provider=self.fallback_name,
            default_model=self.fallback_model,
            default_decoding=None,
        )
        self.last_metadata = {
            **fb_meta,
            "fallback_used": True,
            "fallback_reason": primary_reason,
        }
        return fb_segments

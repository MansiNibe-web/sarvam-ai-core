from __future__ import annotations

import json
import math
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

_REAL_TEXT_RE = re.compile(r"[\w\u0900-\u097F]", re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")
_SENTENCE_END_CHARS = (".", "!", "?", "।", "॥")
_CLAUSE_PUNCT_RE = re.compile(r"(?<=[।॥.!?])\s+|(?<=[,;:])\s+")


class Segment(BaseModel):
    """Represents a single timed speech segment across transcription, translation, and TTS."""

    model_config = ConfigDict(validate_assignment=True)

    segment_id: int = Field(ge=1)
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    text: str
    warning: str | None = None

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def __setitem__(self, key: str, value: Any) -> None:
        setattr(self, key, value)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


class Transcriber(ABC):
    """Abstract interface for speech-to-text transcription providers."""

    @abstractmethod
    def transcribe(self, audio_path: Path, language: str = "mr") -> list[Segment]:
        """Transcribe an audio file into ordered timed segments."""


def _normalize_for_hallucination_check(text: str) -> str:
    cleaned = _WHITESPACE_RE.sub(" ", text.strip().lower())
    return cleaned.strip(".,!?;:\"'`।॥- ")


def _has_real_text(text: str) -> bool:
    return bool(_REAL_TEXT_RE.search(text))


def _is_internal_repetition_hallucination(text: str) -> bool:
    """Detect when a single segment repeats the same short phrase 3+ times."""
    normalized = _WHITESPACE_RE.sub(" ", text.strip())
    words = normalized.split()
    if len(words) < 3:
        return False
    for phrase_len in range(1, min(6, len(words) // 3 + 1)):
        if len(words) % phrase_len != 0:
            continue
        repeats = len(words) // phrase_len
        if repeats >= 3:
            unit = words[:phrase_len]
            if all(words[i * phrase_len : (i + 1) * phrase_len] == unit for i in range(repeats)):
                return True
    return False


def _drop_repeated_runs(segments: list[Segment]) -> list[Segment]:
    """Drop runs of 3+ consecutive segments with identical normalized text."""
    if not segments:
        return []

    kept: list[Segment] = []
    idx = 0
    total = len(segments)
    while idx < total:
        norm = _normalize_for_hallucination_check(segments[idx].text)
        run_end = idx + 1
        while run_end < total and _normalize_for_hallucination_check(segments[run_end].text) == norm:
            run_end += 1
        run_len = run_end - idx
        if run_len >= 3:
            idx = run_end
            continue
        kept.extend(segments[idx:run_end])
        idx = run_end
    return kept


def _split_long_segment(seg: Segment, max_duration_sec: float = 15.0) -> list[Segment]:
    """Split segments longer than max_duration_sec at punctuation (or word boundaries)."""
    duration = seg.end - seg.start
    if duration <= max_duration_sec:
        return [seg]

    text = _WHITESPACE_RE.sub(" ", seg.text).strip()
    if not text:
        return []

    target_chunks = max(2, math.ceil(duration / max_duration_sec))
    pieces = [p.strip() for p in _CLAUSE_PUNCT_RE.split(text) if p.strip()]

    # If punctuation produced fewer pieces than needed, fall back to splitting on words.
    if len(pieces) < 2:
        words = text.split()
        if len(words) < 2:
            return [seg]
        chunk_words = max(1, math.ceil(len(words) / target_chunks))
        pieces = [
            " ".join(words[i : i + chunk_words])
            for i in range(0, len(words), chunk_words)
        ]
    else:
        # Group punctuation clauses into <= target_chunks balanced chunks so we don't over-fragment.
        grouped: list[str] = []
        target_char_len = max(1, len(text) // target_chunks)
        current: list[str] = []
        current_len = 0
        for piece in pieces:
            if current and (current_len + len(piece) > target_char_len * 1.15) and len(grouped) < target_chunks - 1:
                grouped.append(" ".join(current))
                current = [piece]
                current_len = len(piece)
            else:
                current.append(piece)
                current_len += len(piece) + 1
        if current:
            grouped.append(" ".join(current))
        pieces = grouped if len(grouped) >= 2 else pieces

    total_chars = sum(len(p) for p in pieces)
    if total_chars <= 0:
        return [seg]

    result: list[Segment] = []
    cursor = seg.start
    for idx, piece in enumerate(pieces):
        if idx == len(pieces) - 1:
            end_ts = seg.end
        else:
            frac = len(piece) / total_chars
            end_ts = round(cursor + duration * frac, 3)
            end_ts = min(max(end_ts, round(cursor + 0.05, 3)), seg.end)
        if end_ts > cursor:
            result.append(
                Segment(
                    segment_id=seg.segment_id,
                    start=round(cursor, 3),
                    end=round(end_ts, 3),
                    text=piece,
                    warning=seg.warning,
                )
            )
        cursor = end_ts

    # Recursively ensure no chunk still exceeds max_duration_sec when words allow splitting.
    final: list[Segment] = []
    for item in result:
        if (item.end - item.start) > max_duration_sec and len(item.text.split()) >= 2 and len(pieces) > 1:
            final.extend(_split_long_segment(item, max_duration_sec=max_duration_sec))
        else:
            final.append(item)
    return final


def postprocess_segments(
    segments: list[Segment],
    min_segment_sec: float = 0.2,
    short_segment_sec: float = 4.0,
    max_merge_gap_sec: float = 1.0,
    max_merged_duration_sec: float = 12.0,
    max_segment_duration_sec: float = 15.0,
) -> list[Segment]:
    """Clean, deduplicate, merge short adjacent segments, split overly long segments, and renumber."""
    filtered: list[Segment] = []
    for seg in segments:
        cleaned_text = _WHITESPACE_RE.sub(" ", (seg.text or "")).strip()
        if not cleaned_text:
            continue
        if not _has_real_text(cleaned_text):
            continue
        duration = float(seg.end) - float(seg.start)
        if duration <= 0:
            continue
        if duration < min_segment_sec and len(_REAL_TEXT_RE.findall(cleaned_text)) < 2:
            continue
        if _is_internal_repetition_hallucination(cleaned_text):
            continue
        filtered.append(
            Segment(
                segment_id=max(1, int(seg.segment_id)),
                start=round(float(seg.start), 3),
                end=round(float(seg.end), 3),
                text=cleaned_text,
                warning=seg.warning,
            )
        )

    filtered.sort(key=lambda s: (s.start, s.end))
    deduped = _drop_repeated_runs(filtered)

    merged: list[Segment] = []
    for seg in deduped:
        if not merged:
            merged.append(seg)
            continue

        prev = merged[-1]
        gap = seg.start - prev.end
        combined_len = seg.end - prev.start
        prev_short = prev.duration < short_segment_sec
        curr_short = seg.duration < short_segment_sec
        prev_incomplete = not prev.text.endswith(_SENTENCE_END_CHARS)

        if gap < max_merge_gap_sec and combined_len < max_merged_duration_sec and (prev_short or curr_short or prev_incomplete):
            merged[-1] = Segment(
                segment_id=prev.segment_id,
                start=prev.start,
                end=max(prev.end, seg.end),
                text=f"{prev.text} {seg.text}".strip(),
                warning=prev.warning or seg.warning,
            )
        else:
            merged.append(seg)

    split_out: list[Segment] = []
    for seg in merged:
        split_out.extend(_split_long_segment(seg, max_duration_sec=max_segment_duration_sec))

    renumbered: list[Segment] = []
    for idx, seg in enumerate(split_out, start=1):
        renumbered.append(
            Segment(
                segment_id=idx,
                start=seg.start,
                end=seg.end,
                text=seg.text,
                warning=seg.warning,
            )
        )
    return renumbered


def save_segments_json(
    segments: list[Segment],
    out_path: Path,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Persist segments and optional metadata to a JSON artifact file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        **(metadata or {}),
        "segment_count": len(segments),
        "segments": [seg.model_dump() for seg in segments],
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path


def load_segments_json(json_path: Path) -> list[Segment]:
    """Load and validate segments from a persisted transcript/translation JSON file."""
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        items = raw.get("segments", [])
    elif isinstance(raw, list):
        items = raw
    else:
        raise ValueError(f"Invalid segments JSON format in {json_path}")
    return [Segment.model_validate(item) for item in items]

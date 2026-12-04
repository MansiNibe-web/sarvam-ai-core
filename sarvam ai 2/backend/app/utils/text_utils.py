from __future__ import annotations

import html
import re

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_BRACKET_TAG_RE = re.compile(r"\[[^\]]+\]")
_MARKDOWN_DECORATION_RE = re.compile(r"[*_`~]+")
_WHITESPACE_RE = re.compile(r"\s+")
_REAL_TEXT_RE = re.compile(r"[\w\u0900-\u097F]", re.UNICODE)
_SENTENCE_END_PUNCT = (".", "!", "?", "।", "॥")


def clean_tts_text(text: str, language: str = "en") -> str:
    """Clean translated text for TTS synthesis without altering numbers or names.

    - Unescapes HTML entities and strips HTML/SSML/bracketed stage tags and markdown symbols.
    - Normalizes all whitespace runs to single spaces.
    - Ensures trailing sentence-ending punctuation for natural TTS prosody.
    - Returns an empty string when no speakable characters remain.
    """
    if not text:
        return ""

    cleaned = html.unescape(text)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = _BRACKET_TAG_RE.sub(" ", cleaned)
    cleaned = _MARKDOWN_DECORATION_RE.sub("", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()

    if not cleaned or not _REAL_TEXT_RE.search(cleaned):
        return ""

    if not cleaned.endswith(_SENTENCE_END_PUNCT):
        lang = language.strip().lower()
        punct = "।" if lang in {"hi", "mr"} else "."
        cleaned = f"{cleaned}{punct}"

    return cleaned

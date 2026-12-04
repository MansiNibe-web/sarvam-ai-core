from pydantic import BaseModel

from app.core.errors import UnsupportedLanguageError


class LanguageInfo(BaseModel):
    """Metadata and provider capabilities for a supported language."""

    code: str
    display_name: str
    can_be_source: bool
    can_be_target: bool
    provider_support: dict[str, bool]


LANGUAGE_REGISTRY: tuple[LanguageInfo, ...] = (
    LanguageInfo(
        code="mr",
        display_name="Marathi",
        can_be_source=True,
        can_be_target=False,
        provider_support={
            "faster_whisper": True,
            "indictrans2": True,
            "edge_tts": False,
            "xtts": False,
            "indic_parler": True,
        },
    ),
    LanguageInfo(
        code="hi",
        display_name="Hindi",
        can_be_source=False,
        can_be_target=True,
        provider_support={
            "faster_whisper": True,
            "indictrans2": True,
            "edge_tts": True,
            "xtts": True,
            "indic_parler": True,
        },
    ),
    LanguageInfo(
        code="en",
        display_name="English",
        can_be_source=False,
        can_be_target=True,
        provider_support={
            "faster_whisper": True,
            "indictrans2": True,
            "edge_tts": True,
            "xtts": True,
            "indic_parler": True,
        },
    ),
)

_LANGUAGES_BY_CODE: dict[str, LanguageInfo] = {lang.code: lang for lang in LANGUAGE_REGISTRY}


def get_all_languages() -> list[LanguageInfo]:
    """Return all registered languages in display order."""
    return list(LANGUAGE_REGISTRY)


def get_language(code: str) -> LanguageInfo | None:
    """Look up a registered language by ISO code."""
    return _LANGUAGES_BY_CODE.get(code.strip().lower())


def validate_source_language(code: str) -> str:
    """Validate that a language code is registered and enabled as a source language."""
    normalized = code.strip().lower()
    lang = _LANGUAGES_BY_CODE.get(normalized)
    if lang is None or not lang.can_be_source:
        supported = ", ".join(item.code for item in LANGUAGE_REGISTRY if item.can_be_source)
        raise UnsupportedLanguageError(
            f"Unsupported source language '{code}'. Supported source languages: {supported}."
        )
    return normalized


def validate_target_languages(codes: list[str]) -> list[str]:
    """Validate and deduplicate target language codes."""
    if not codes:
        raise UnsupportedLanguageError("At least one target language must be selected.")
    validated: list[str] = []
    seen: set[str] = set()
    supported = ", ".join(item.code for item in LANGUAGE_REGISTRY if item.can_be_target)
    for raw_code in codes:
        normalized = raw_code.strip().lower()
        lang = _LANGUAGES_BY_CODE.get(normalized)
        if lang is None or not lang.can_be_target:
            raise UnsupportedLanguageError(
                f"Unsupported target language '{raw_code}'. Supported target languages: {supported}."
            )
        if normalized not in seen:
            seen.add(normalized)
            validated.append(normalized)
    return validated

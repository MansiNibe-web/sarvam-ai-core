from __future__ import annotations

from abc import ABC, abstractmethod

from app.core.errors import TranslationError
from app.services.transcription.base import Segment


class Translator(ABC):
    """Abstract interface for segment-level text translation providers."""

    @abstractmethod
    def translate(
        self,
        segments: list[Segment],
        src_lang: str,
        tgt_lang: str,
    ) -> list[Segment]:
        """Translate segments from src_lang to tgt_lang, preserving segment_id, start, and end."""


class LLMTranslatorStub(Translator):
    """Optional LLM-based Translator stub (disabled by default) demonstrating provider swappability."""

    def __init__(self, enabled: bool = False, model_name: str = "unconfigured-llm") -> None:
        self.enabled = enabled
        self.model_name = model_name

    def translate(
        self,
        segments: list[Segment],
        src_lang: str,
        tgt_lang: str,
    ) -> list[Segment]:
        if not self.enabled:
            raise TranslationError(
                "LLMTranslatorStub is disabled by default. Configure TRANSLATION_PROVIDER=indictrans2 "
                "or implement a custom LLM client before enabling."
            )
        raise TranslationError(
            f"LLMTranslatorStub ({self.model_name}) does not have an active API backend configured."
        )

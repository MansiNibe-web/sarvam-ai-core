import pytest

from app.core.errors import TTSError, TranslationError
from app.services.dubbing_pipeline import aggregate_project_status
from app.services.transcription.base import Segment, postprocess_segments
from app.services.translation.base import LLMTranslatorStub
from app.services.tts.edge_tts_impl import EdgeTTSProvider
from app.services.tts.factory import get_tts_provider
from app.services.tts.indic_parler_impl import IndicParlerTTSProvider
from app.services.tts.xtts_impl import XTTSProvider
from app.utils.text_utils import clean_tts_text


def test_clean_tts_text_strips_markup_and_ensures_punctuation() -> None:
    assert clean_tts_text("  <speak>Hello   **world**</speak>  ", language="en") == "Hello world."
    assert clean_tts_text("नमस्ते [music]   दुनिया", language="hi") == "नमस्ते दुनिया।"
    assert clean_tts_text("Already done!", language="en") == "Already done!"
    assert clean_tts_text("पहले से पूर्ण।", language="hi") == "पहले से पूर्ण।"
    assert clean_tts_text("<b>   </b> [applause] ***", language="en") == ""
    assert clean_tts_text("Version 2.0 launched in 2026", language="en") == "Version 2.0 launched in 2026."


def test_postprocess_segments_drops_hallucinations_and_empty() -> None:
    raw = [
        Segment(segment_id=1, start=0.0, end=0.5, text="   "),
        Segment(segment_id=2, start=0.5, end=0.65, text="."),  # <0.2s & no real text
        Segment(segment_id=3, start=1.0, end=2.0, text="सबस्क्राइब करा."),
        Segment(segment_id=4, start=2.2, end=3.2, text="सबस्क्राइब करा."),
        Segment(segment_id=5, start=3.4, end=4.4, text="सबस्क्राइब करा."),  # 3x repeated run
        Segment(segment_id=6, start=5.0, end=6.5, text="नमस्कार मित्रांनो."),
        Segment(segment_id=7, start=7.0, end=8.5, text="धन्यवाद धन्यवाद धन्यवाद धन्यवाद"),  # internal loop
    ]

    cleaned = postprocess_segments(raw)
    assert len(cleaned) == 1
    assert cleaned[0].segment_id == 1
    assert cleaned[0].text == "नमस्कार मित्रांनो."


def test_postprocess_segments_merges_short_and_splits_long() -> None:
    raw = [
        Segment(segment_id=10, start=0.0, end=1.8, text="नमस्कार"),
        Segment(segment_id=11, start=2.2, end=3.9, text="मित्रांनो."),  # gap 0.4 < 1.0, combined 3.9 < 12 -> merge
        Segment(segment_id=12, start=6.0, end=7.5, text="वेगळे वाक्य."),  # gap 2.1 >= 1.0 -> separate
        Segment(
            segment_id=13,
            start=10.0,
            end=34.0,  # 24s > 15s -> split at punctuation
            text="हे पहिले वाक्य आहे. हे दुसरे वाक्य आहे. हे तिसरे वाक्य आहे. हे चौथे वाक्य आहे.",
        ),
    ]

    cleaned = postprocess_segments(raw)
    assert [s.segment_id for s in cleaned] == list(range(1, len(cleaned) + 1))
    assert cleaned[0].text == "नमस्कार मित्रांनो."
    assert cleaned[0].start == 0.0
    assert cleaned[0].end == 3.9
    assert cleaned[1].text == "वेगळे वाक्य."
    # Long 24s segment must be split into >= 2 segments each <= ~15s
    long_parts = cleaned[2:]
    assert len(long_parts) >= 2
    assert long_parts[0].start == 10.0
    assert long_parts[-1].end == 34.0
    for part in long_parts:
        assert part.duration <= 15.5


def test_aggregate_project_status() -> None:
    assert aggregate_project_status([]) == "uploaded"
    assert aggregate_project_status(["completed", "completed"]) == "completed"
    assert aggregate_project_status(["completed", "partial_warning"]) == "completed"
    assert aggregate_project_status(["completed", "failed"]) == "partial"
    assert aggregate_project_status(["failed", "failed"]) == "failed"
    assert aggregate_project_status(["completed", "translating"]) == "processing"


def test_segment_dict_access_and_provider_factories() -> None:
    seg = Segment(segment_id=1, start=0.0, end=1.0, text="Hello")
    seg["warning"] = "fallback"
    assert seg.warning == "fallback"
    assert seg["warning"] == "fallback"

    stub = LLMTranslatorStub()
    with pytest.raises(TranslationError, match="disabled by default"):
        stub.translate([seg], "mr", "hi")

    assert isinstance(get_tts_provider("edge_tts"), EdgeTTSProvider)
    assert isinstance(get_tts_provider("indic_parler"), IndicParlerTTSProvider)
    assert isinstance(get_tts_provider("xtts"), XTTSProvider)
    with pytest.raises(TTSError, match="Unsupported TTS provider"):
        get_tts_provider("unknown_tts")

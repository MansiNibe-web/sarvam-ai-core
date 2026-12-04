from __future__ import annotations

import logging
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import soundfile as sf

from app.core.config import Settings
from app.core.errors import TranscriptionError
from app.services.dubbing_pipeline import DubbingPipeline
from app.services.transcription import faster_whisper_impl, indicconformer_impl
from app.services.transcription.base import Segment, Transcriber, postprocess_segments
from app.services.transcription.factory import get_transcriber
from app.services.transcription.fallback import FallbackTranscriber, validate_transcript
from app.services.transcription.faster_whisper_impl import FasterWhisperTranscriber
from app.services.transcription.indicconformer_impl import (
    IndicConformerTranscriber,
    chunk_vad_regions,
    unload_indicconformer_models,
)
from tests.test_dubbing_pipeline import FakeTranslator, FakeTTSProvider, _make_fake_media_hooks, _setup_project


def _write_wav(path: Path, duration_sec: float = 6.0, sr: int = 16000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(round(duration_sec * sr))
    sf.write(str(path), np.zeros(n, dtype=np.float32), sr, subtype="PCM_16")
    return path


class _StubTranscriber(Transcriber):
    def __init__(
        self,
        segments: list[Segment] | None = None,
        exc: Exception | None = None,
        provider_name: str = "stub",
        model_name: str = "stub-model",
    ) -> None:
        self._segments = segments or []
        self._exc = exc
        self.calls = 0
        self.unload_calls = 0
        self.last_metadata = {
            "provider": provider_name,
            "model": model_name,
            "decoding": "ctc" if provider_name == "indicconformer" else None,
        }

    def unload(self) -> None:
        self.unload_calls += 1

    def transcribe(self, audio_path: Path, language: str = "mr") -> list[Segment]:
        self.calls += 1
        if self._exc is not None:
            raise self._exc
        return [s.model_copy() for s in self._segments]


def test_settings_transcription_defaults_and_rejects_unknown_providers() -> None:
    defaults = Settings()
    assert defaults.TRANSCRIPTION_PRIMARY == "indicconformer"
    assert defaults.TRANSCRIPTION_FALLBACK == "whisper"
    assert defaults.ENABLE_TRANSCRIPTION_FALLBACK is True
    assert defaults.INDICCONFORMER_MODEL_ID == "ai4bharat/indic-conformer-600m-multilingual"
    assert defaults.INDICCONFORMER_DECODING == "ctc"
    assert defaults.INDICCONFORMER_MAX_CHUNK_SEC == 20.0
    assert defaults.FORCE_RETRANSCRIBE is False

    with pytest.raises(ValueError, match="TRANSCRIPTION_PRIMARY"):
        Settings(TRANSCRIPTION_PRIMARY="unknown_stt")
    with pytest.raises(ValueError, match="TRANSCRIPTION_FALLBACK"):
        Settings(TRANSCRIPTION_FALLBACK="other_stt")
    with pytest.raises(ValueError, match="INDICCONFORMER_DECODING"):
        Settings(INDICCONFORMER_DECODING="beam")


def test_factory_selection_modes() -> None:
    default_t = get_transcriber(Settings())
    assert isinstance(default_t, FallbackTranscriber)
    assert isinstance(default_t.primary, IndicConformerTranscriber)
    assert isinstance(default_t.fallback, FasterWhisperTranscriber)

    no_fb = get_transcriber(Settings(ENABLE_TRANSCRIPTION_FALLBACK=False))
    assert isinstance(no_fb, IndicConformerTranscriber)

    none_fb = get_transcriber(Settings(TRANSCRIPTION_FALLBACK="none"))
    assert isinstance(none_fb, IndicConformerTranscriber)

    whisper_primary = get_transcriber(Settings(TRANSCRIPTION_PRIMARY="whisper"))
    assert isinstance(whisper_primary, FasterWhisperTranscriber)


def test_fallback_primary_succeeds_does_not_call_fallback(tmp_path: Path) -> None:
    wav = _write_wav(tmp_path / "clip.wav", duration_sec=6.0)
    primary = _StubTranscriber(
        segments=[Segment(segment_id=1, start=0.2, end=4.0, text="नमस्कार मित्रांनो आज आपण बोलणार आहोत.")],
        provider_name="indicconformer",
        model_name="ai4bharat/indic-conformer-600m-multilingual",
    )
    fallback = _StubTranscriber(
        segments=[Segment(segment_id=1, start=0.2, end=4.0, text="बॅकअप मजकूर.")],
        provider_name="whisper",
        model_name="faster-whisper/large-v3-turbo",
    )
    wrapper = FallbackTranscriber(
        primary=primary,
        fallback=fallback,
        primary_name="indicconformer",
        fallback_name="whisper",
    )

    result = wrapper.transcribe(wav, language="mr")
    assert len(result) == 1
    assert primary.calls == 1
    assert fallback.calls == 0
    assert primary.unload_calls == 0
    assert wrapper.last_metadata["provider"] == "indicconformer"
    assert wrapper.last_metadata["fallback_used"] is False
    assert wrapper.last_metadata["fallback_reason"] is None


def test_fallback_used_when_primary_raises(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    wav = _write_wav(tmp_path / "clip.wav", duration_sec=6.0)
    primary = _StubTranscriber(
        exc=TranscriptionError("CUDA OOM while loading IndicConformer"),
        provider_name="indicconformer",
    )
    fallback = _StubTranscriber(
        segments=[Segment(segment_id=1, start=0.3, end=4.5, text="मलाही आज बोललंच पाहिजे.")],
        provider_name="whisper",
        model_name="faster-whisper/large-v3-turbo",
    )
    unloader_called = {"count": 0}
    wrapper = FallbackTranscriber(
        primary=primary,
        fallback=fallback,
        primary_name="indicconformer",
        fallback_name="whisper",
        primary_unloader=lambda: unloader_called.__setitem__("count", unloader_called["count"] + 1),
    )

    with caplog.at_level(logging.WARNING):
        result = wrapper.transcribe(wav, language="mr")

    assert len(result) == 1
    assert result[0].text == "मलाही आज बोललंच पाहिजे."
    assert primary.calls == 1
    assert fallback.calls == 1
    assert primary.unload_calls == 1
    assert unloader_called["count"] == 1
    assert wrapper.last_metadata["provider"] == "whisper"
    assert wrapper.last_metadata["fallback_used"] is True
    assert "CUDA OOM" in (wrapper.last_metadata["fallback_reason"] or "")
    assert any("falling back" in rec.message.lower() for rec in caplog.records)


@pytest.mark.parametrize(
    ("bad_segments", "expected_reason_substr"),
    [
        ([], "no non-empty segments"),
        ([Segment(segment_id=1, start=0.2, end=3.5, text="Hello world this is English only.")], "devanagari"),
        (
            [Segment(segment_id=1, start=0.2, end=4.5, text="हो हो हो हो हो हो हो हो")],
            "repetition loop",
        ),
    ],
)
def test_fallback_used_when_primary_returns_invalid_output(
    tmp_path: Path,
    bad_segments: list[Segment],
    expected_reason_substr: str,
) -> None:
    wav = _write_wav(tmp_path / "clip.wav", duration_sec=6.0)
    primary = _StubTranscriber(segments=bad_segments, provider_name="indicconformer")
    fallback = _StubTranscriber(
        segments=[Segment(segment_id=1, start=0.2, end=4.5, text="आज हवामान खूप छान आहे.")],
        provider_name="whisper",
        model_name="faster-whisper/large-v3-turbo",
    )
    wrapper = FallbackTranscriber(
        primary=primary,
        fallback=fallback,
        primary_name="indicconformer",
        fallback_name="whisper",
    )

    result = wrapper.transcribe(wav, language="mr")
    assert len(result) == 1
    assert fallback.calls == 1
    assert primary.unload_calls == 1
    assert wrapper.last_metadata["provider"] == "whisper"
    assert wrapper.last_metadata["fallback_used"] is True
    assert expected_reason_substr in (wrapper.last_metadata["fallback_reason"] or "").lower()


def test_both_fail_raises_transcription_error_with_both_reasons(tmp_path: Path) -> None:
    wav = _write_wav(tmp_path / "clip.wav", duration_sec=6.0)
    primary = _StubTranscriber(exc=TranscriptionError("IndicConformer model missing"), provider_name="indicconformer")
    fallback = _StubTranscriber(exc=RuntimeError("Whisper weights corrupted"), provider_name="whisper")
    wrapper = FallbackTranscriber(
        primary=primary,
        fallback=fallback,
        primary_name="indicconformer",
        fallback_name="whisper",
    )

    with pytest.raises(TranscriptionError) as exc_info:
        wrapper.transcribe(wav, language="mr")

    msg = exc_info.value.message
    assert "IndicConformer model missing" in msg
    assert "Whisper weights corrupted" in msg


def test_disable_fallback_propagates_primary_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    wav = _write_wav(tmp_path / "clip.wav", duration_sec=4.0)
    settings = Settings(
        TRANSCRIPTION_PRIMARY="indicconformer",
        ENABLE_TRANSCRIPTION_FALLBACK=False,
    )
    transcriber = get_transcriber(settings)
    assert isinstance(transcriber, IndicConformerTranscriber)

    whisper_calls = {"count": 0}
    monkeypatch.setattr(
        FasterWhisperTranscriber,
        "transcribe",
        lambda *_a, **_kw: whisper_calls.__setitem__("count", whisper_calls["count"] + 1) or [],
    )
    monkeypatch.setattr(
        indicconformer_impl,
        "_detect_speech_regions",
        lambda **_kw: [(0.1, 3.0)],
    )
    monkeypatch.setattr(
        indicconformer_impl,
        "_get_indicconformer_model",
        lambda **_kw: (_ for _ in ()).throw(TranscriptionError("Simulated primary load failure")),
    )

    with pytest.raises(TranscriptionError, match="Simulated primary load failure"):
        transcriber.transcribe(wav, language="mr")
    assert whisper_calls["count"] == 0


def test_validate_transcript_rules() -> None:
    # 1. Valid Marathi
    valid, reasons = validate_transcript(
        [
            Segment(segment_id=1, start=0.2, end=3.2, text="नमस्कार मित्रांनो आज आपण मराठी बोलूया."),
            Segment(segment_id=2, start=3.5, end=6.5, text="हा एक महत्त्वाचा प्रकल्प आहे."),
        ],
        audio_duration_sec=7.0,
        language="mr",
    )
    assert valid is True
    assert reasons == []

    # 2. Empty
    valid, reasons = validate_transcript([], audio_duration_sec=5.0, language="mr")
    assert valid is False
    assert any("no non-empty" in r.lower() for r in reasons)

    # 3. Non-Devanagari for Marathi
    valid, reasons = validate_transcript(
        [Segment(segment_id=1, start=0.2, end=3.0, text="This is mostly English text with अ")],
        audio_duration_sec=4.0,
        language="mr",
    )
    assert valid is False
    assert any("devanagari" in r.lower() for r in reasons)

    # 4. Too short text vs speech duration (< 1 char per 3s)
    valid, reasons = validate_transcript(
        [Segment(segment_id=1, start=0.0, end=12.0, text="अ")],
        audio_duration_sec=13.0,
        language="mr",
    )
    assert valid is False
    assert any("too short" in r.lower() for r in reasons)

    # 5. Too dense text vs speech duration (> 25 chars/sec)
    valid, reasons = validate_transcript(
        [Segment(segment_id=1, start=0.0, end=1.0, text="मराठी" * 20)],
        audio_duration_sec=2.0,
        language="mr",
    )
    assert valid is False
    assert any("dense" in r.lower() for r in reasons)

    # 6. Repetition dominance (single token > 40% and multi-word phrase loop)
    valid, reasons = validate_transcript(
        [Segment(segment_id=1, start=0.0, end=4.0, text="धन्यवाद धन्यवाद धन्यवाद धन्यवाद मित्रांनो")],
        audio_duration_sec=5.0,
        language="mr",
    )
    assert valid is False
    assert any("repetition" in r.lower() for r in reasons)

    valid_phrase, reasons_phrase = validate_transcript(
        [
            Segment(
                segment_id=1,
                start=0.0,
                end=6.0,
                text="मी आज गेलो मी आज गेलो मी आज गेलो मी आज गेलो",
            )
        ],
        audio_duration_sec=7.0,
        language="mr",
    )
    assert valid_phrase is False
    assert any("repetition" in r.lower() for r in reasons_phrase)

    # 7. Non-monotonic / out-of-bounds timestamps
    valid, reasons = validate_transcript(
        [
            Segment(segment_id=1, start=3.0, end=5.0, text="पहिले वाक्य आहे."),
            Segment(segment_id=2, start=2.0, end=4.0, text="दुसरे वाक्य आहे."),
        ],
        audio_duration_sec=6.0,
        language="mr",
    )
    assert valid is False
    assert any("monotonic" in r.lower() for r in reasons)

    valid_oob, reasons_oob = validate_transcript(
        [Segment(segment_id=1, start=0.0, end=12.0, text="हे वाक्य ऑडिओच्या बाहेर जाते.")],
        audio_duration_sec=5.0,
        language="mr",
    )
    assert valid_oob is False
    assert any("exceeds audio duration" in r.lower() for r in reasons_oob)


def test_chunk_vad_regions_pure_logic() -> None:
    # 1. Drops tiny chunks (< 0.3s) and merges short gaps (< 0.8s) while <= 20s
    regions = [
        (0.1, 0.25),   # isolated 0.15s -> gap 1.75s to next -> dropped
        (2.0, 5.0),
        (5.5, 8.0),    # gap 0.5s < 0.8s -> merged to (2.0, 8.0)
        (9.2, 12.0),   # gap 1.2s >= 0.8s -> separate
    ]
    chunks = chunk_vad_regions(regions, audio=None, max_chunk_sec=20.0)
    assert chunks == [(2.0, 8.0), (9.2, 12.0)]

    # 2. Does not merge if combined chunk would exceed max_chunk_sec
    chunks_bounded = chunk_vad_regions(
        [(0.0, 12.0), (12.3, 22.0)],
        audio=None,
        max_chunk_sec=20.0,
    )
    assert chunks_bounded == [(0.0, 12.0), (12.3, 22.0)]

    # 3. Splits overlong region at lowest-energy point near limit
    sr = 16000
    total_sec = 25.0
    t = np.arange(int(total_sec * sr), dtype=np.float32) / float(sr)
    audio = 0.5 * np.sin(2.0 * np.pi * 220.0 * t).astype(np.float32)
    # Place a quiet dip around 17.5s - 18.0s (inside [15.0s, 20.0s] search window)
    audio[int(17.5 * sr) : int(18.0 * sr)] = 0.001

    split_chunks = chunk_vad_regions([(0.0, 25.0)], audio=audio, sample_rate=sr, max_chunk_sec=20.0)
    assert len(split_chunks) == 2
    assert split_chunks[0][0] == 0.0
    assert 17.4 <= split_chunks[0][1] <= 18.1
    assert split_chunks[1][0] == split_chunks[0][1]
    assert split_chunks[1][1] == 25.0
    for s, e in split_chunks:
        assert (e - s) <= 20.0
        assert (e - s) >= 0.3


def test_indicconformer_transcriber_end_to_end_mocked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wav = _write_wav(tmp_path / "speech.wav", duration_sec=6.0)
    settings = Settings(STORAGE_PATH=str(tmp_path / "storage"), DEVICE="cpu", HF_TOKEN="hf_secret")

    monkeypatch.setattr(indicconformer_impl, "_MODEL_CACHE", {})
    monkeypatch.setattr(
        indicconformer_impl,
        "_detect_speech_regions",
        lambda **_kw: [(0.2, 2.5), (3.6, 5.5)],
    )

    calls: list[tuple[tuple[int, ...], str, str]] = []

    class FakeModel:
        def to(self, _device: str) -> "FakeModel":
            return self

        def eval(self) -> "FakeModel":
            return self

        def __call__(self, waveform, lang: str, decoding: str) -> str:
            calls.append((tuple(waveform.shape), lang, decoding))
            return "नमस्कार मित्रांनो." if len(calls) == 1 else ""

    fake_auto_model = MagicMock()
    fake_auto_model.from_pretrained.return_value = FakeModel()
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoModel=fake_auto_model))

    transcriber = IndicConformerTranscriber(settings=settings)
    segments = transcriber.transcribe(wav, language="mr")

    assert len(segments) == 1
    assert segments[0].segment_id == 1
    assert segments[0].start == 0.2
    assert segments[0].end == 2.5
    assert segments[0].text == "नमस्कार मित्रांनो."
    assert transcriber.last_chunk_count == 2
    assert len(calls) == 2
    assert calls[0][1:] == ("mr", "ctc")

    # Unload releases cached model
    assert len(indicconformer_impl._MODEL_CACHE) == 1
    unload_indicconformer_models()
    assert len(indicconformer_impl._MODEL_CACHE) == 0


def test_whisper_postprocess_behavior_identical_after_refactor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wav = _write_wav(tmp_path / "sample.wav", duration_sec=35.0)
    raw_items = [
        SimpleNamespace(start=0.0, end=0.0, text="रिकामे"),
        SimpleNamespace(start=0.5, end=1.8, text="नमस्कार"),
        SimpleNamespace(start=2.1, end=3.6, text="मित्रांनो."),
        SimpleNamespace(start=5.0, end=6.0, text="सबस्क्राइब करा."),
        SimpleNamespace(start=6.2, end=7.2, text="सबस्क्राइब करा."),
        SimpleNamespace(start=7.4, end=8.4, text="सबस्क्राइब करा."),
        SimpleNamespace(
            start=10.0,
            end=32.0,
            text="हे पहिले वाक्य आहे. हे दुसरे वाक्य आहे. हे तिसरे वाक्य आहे.",
        ),
    ]
    expected = postprocess_segments(
        [
            Segment(segment_id=idx, start=round(item.start, 3), end=round(item.end, 3), text=item.text)
            for idx, item in enumerate(raw_items, start=1)
        ]
    )

    fake_model = MagicMock()
    fake_model.transcribe.return_value = (raw_items, SimpleNamespace(language="mr"))
    monkeypatch.setattr(faster_whisper_impl, "_MODEL_CACHE", {})
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=MagicMock(return_value=fake_model)))

    transcriber = FasterWhisperTranscriber(settings=Settings(DEVICE="cpu"))
    actual = transcriber.transcribe(wav, language="mr")
    assert actual == expected


def test_pipeline_writes_transcript_meta_and_respects_force_retranscribe(
    test_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_factory, project_id = _setup_project(test_settings, duration_sec=6.0)
    _, fake_extract, fake_merge, fake_probe = _make_fake_media_hooks(6.0)

    primary = _StubTranscriber(
        exc=TranscriptionError("Simulated IndicConformer failure"),
        provider_name="indicconformer",
    )
    fallback = _StubTranscriber(
        segments=[Segment(segment_id=1, start=0.2, end=4.0, text="नमस्कार मित्रांनो आज हवामान छान आहे.")],
        provider_name="whisper",
        model_name="faster-whisper/large-v3-turbo",
    )
    wrapper = FallbackTranscriber(
        primary=primary,
        fallback=fallback,
        primary_name="indicconformer",
        fallback_name="whisper",
    )
    monkeypatch.setattr("app.services.dubbing_pipeline.get_transcriber", lambda settings: wrapper)

    pipeline = DubbingPipeline(
        settings=test_settings,
        session_factory=session_factory,
        translator=FakeTranslator(),
        tts_provider=FakeTTSProvider(),
        audio_extractor=fake_extract,
        video_merger=fake_merge,
        media_prober=fake_probe,
    )
    job = pipeline.run(project_id, "hi")
    assert job.status == "completed"
    assert fallback.calls == 1

    transcript_dir = test_settings.get_storage_dir("transcripts", project_id, create=False)
    transcript_payload = (transcript_dir / "transcript.json").read_text(encoding="utf-8")
    meta_payload = (transcript_dir / "transcript_meta.json").read_text(encoding="utf-8")
    assert '"provider": "whisper"' in transcript_payload
    assert '"fallback_used": true' in transcript_payload
    assert '"provider": "whisper"' in meta_payload
    assert '"fallback_used": true' in meta_payload

    # Re-run with FORCE_RETRANSCRIBE=false -> cached transcript used
    pipeline.run(project_id, "en")
    assert fallback.calls == 1

    # Re-run with FORCE_RETRANSCRIBE=true -> cache ignored and transcription re-runs
    test_settings.FORCE_RETRANSCRIBE = True
    pipeline.run(project_id, "en")
    assert fallback.calls == 2


def test_scripts_test_indicconformer_and_compare_transcribers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts import compare_transcribers, test_indicconformer

    wav = _write_wav(tmp_path / "clip.wav", duration_sec=4.0)
    out_json = tmp_path / "ic_out.json"

    fake_segs = [Segment(segment_id=1, start=0.2, end=3.2, text="नमस्कार मित्रांनो.")]
    monkeypatch.setattr(
        test_indicconformer.IndicConformerTranscriber,
        "transcribe",
        lambda self, _path, language="mr": fake_segs,
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["test_indicconformer.py", str(wav), "--device", "cpu", "--out", str(out_json)],
    )
    assert test_indicconformer.main() == 0
    assert out_json.exists()
    content = out_json.read_text(encoding="utf-8")
    assert '"provider": "indicconformer"' in content
    assert "नमस्कार मित्रांनो." in content

    assert compare_transcribers.word_overlap_similarity("आज हवामान छान आहे", "आज हवामान छान") == pytest.approx(0.75)
    assert compare_transcribers.compute_wer("आज हवामान छान आहे", "आज हवामान छान आहे") == 0.0
    assert compare_transcribers.compute_wer("आज हवामान छान आहे", "आज हवामान वाईट आहे") == pytest.approx(0.25)


import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import soundfile as sf

from app.core.config import Settings
from app.services.transcription import faster_whisper_impl
from app.services.transcription.base import Segment, postprocess_segments
from app.services.transcription.faster_whisper_impl import FasterWhisperTranscriber


def _write_dummy_wav(path: Path, duration_sec: float = 1.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(round(duration_sec * 16000))
    sf.write(str(path), np.zeros(n, dtype=np.float32), 16000, subtype="PCM_16")
    return path


def test_settings_whisper_defaults_and_validation() -> None:
    defaults = Settings()
    assert defaults.WHISPER_MODEL_SIZE == "large-v3-turbo"
    assert defaults.WHISPER_BEAM_SIZE == 5
    assert defaults.WHISPER_VAD_FILTER is True
    assert defaults.WHISPER_CONDITION_ON_PREVIOUS_TEXT is False

    custom = Settings(
        WHISPER_BEAM_SIZE=10,
        WHISPER_VAD_FILTER=False,
        WHISPER_CONDITION_ON_PREVIOUS_TEXT=True,
    )
    assert custom.WHISPER_BEAM_SIZE == 10
    assert custom.WHISPER_VAD_FILTER is False
    assert custom.WHISPER_CONDITION_ON_PREVIOUS_TEXT is True

    with pytest.raises(Exception):
        Settings(WHISPER_BEAM_SIZE=0)


def test_faster_whisper_transcriber_passes_configured_args_and_caches_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    wav_path = _write_dummy_wav(tmp_path / "audio.wav")
    storage_dir = tmp_path / "storage"
    settings = Settings(
        STORAGE_PATH=str(storage_dir),
        DEVICE="cpu",
        WHISPER_MODEL_SIZE="large-v3-turbo",
        WHISPER_COMPUTE_TYPE="int8",
        WHISPER_BEAM_SIZE=10,
        WHISPER_VAD_FILTER=False,
        WHISPER_CONDITION_ON_PREVIOUS_TEXT=True,
    )
    settings.ensure_storage_dirs()

    fake_model = MagicMock()
    fake_model.transcribe.return_value = (
        [
            SimpleNamespace(start=0.0, end=2.5, text="नमस्कार मित्रांनो."),
            SimpleNamespace(start=2.8, end=5.1, text="आज आपण मराठी बोलूया."),
        ],
        SimpleNamespace(language="mr"),
    )
    model_factory = MagicMock(return_value=fake_model)

    monkeypatch.setattr(faster_whisper_impl, "_MODEL_CACHE", {})
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=model_factory))

    transcriber = FasterWhisperTranscriber(settings=settings)
    with caplog.at_level(logging.INFO):
        segments_1 = transcriber.transcribe(wav_path, language="", project_id="proj_unit1")
        segments_2 = transcriber.transcribe(wav_path, language="mr")

    assert len(segments_1) == 1  # merged short segments (<4s, gap 0.3s < 1.0s)
    assert segments_1[0].text == "नमस्कार मित्रांनो. आज आपण मराठी बोलूया."
    assert len(segments_2) == 1

    # Model loaded only once via lazy cache
    model_factory.assert_called_once_with("large-v3-turbo", device="cpu", compute_type="int8")
    assert fake_model.transcribe.call_count == 2

    _, kwargs = fake_model.transcribe.call_args
    assert kwargs["language"] == "mr"
    assert kwargs["task"] == "transcribe"
    assert kwargs["beam_size"] == 10
    assert kwargs["vad_filter"] is False
    assert kwargs["condition_on_previous_text"] is True

    transcript_file = settings.get_storage_dir("transcripts", "proj_unit1", create=False) / "transcript.json"
    saved = json.loads(transcript_file.read_text(encoding="utf-8"))
    assert saved["project_id"] == "proj_unit1"
    assert saved["language"] == "mr"
    assert saved["model"] == "faster-whisper/large-v3-turbo"
    assert saved["device"] == "cpu"
    assert saved["compute_type"] == "int8"
    assert saved["beam_size"] == 10
    assert saved["vad_filter"] is False
    assert saved["condition_on_previous_text"] is True
    assert saved["segment_count"] == 1


def test_standalone_test_whisper_cli_arguments_and_backward_compat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts import test_whisper

    wav_path = _write_dummy_wav(tmp_path / "sample.wav")
    out_default = tmp_path / "out_default.json"
    out_custom = tmp_path / "out_custom.json"

    fake_model = MagicMock()
    fake_model.transcribe.side_effect = lambda *_a, **_kw: (
        [SimpleNamespace(start=0.0, end=2.0, text="मला ही आज बोललंच पाहिजे.")],
        SimpleNamespace(language="mr"),
    )
    model_factory = MagicMock(return_value=fake_model)
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=model_factory))

    # 1. Backward-compatible defaults
    monkeypatch.setattr(
        sys,
        "argv",
        ["test_whisper.py", str(wav_path), "--device", "cpu", "--out", str(out_default)],
    )
    assert test_whisper.main() == 0
    _, default_kwargs = fake_model.transcribe.call_args_list[0]
    assert default_kwargs["language"] == "mr"
    assert default_kwargs["task"] == "transcribe"
    assert default_kwargs["beam_size"] == 5
    assert default_kwargs["vad_filter"] is True
    assert default_kwargs["condition_on_previous_text"] is False

    default_payload = json.loads(out_default.read_text(encoding="utf-8"))
    assert default_payload["model_size"] == "small"
    assert default_payload["beam_size"] == 5
    assert default_payload["vad_filter"] is True
    assert default_payload["condition_on_previous_text"] is False

    # 2. Custom decoding flags
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "test_whisper.py",
            str(wav_path),
            "--lang",
            "mr",
            "--model-size",
            "large-v3-turbo",
            "--device",
            "cpu",
            "--beam-size",
            "10",
            "--no-vad",
            "--condition-on-previous-text",
            "--out",
            str(out_custom),
        ],
    )
    assert test_whisper.main() == 0
    _, custom_kwargs = fake_model.transcribe.call_args_list[1]
    assert custom_kwargs["beam_size"] == 10
    assert custom_kwargs["vad_filter"] is False
    assert custom_kwargs["condition_on_previous_text"] is True

    custom_payload = json.loads(out_custom.read_text(encoding="utf-8"))
    assert custom_payload["model_size"] == "large-v3-turbo"
    assert custom_payload["beam_size"] == 10
    assert custom_payload["vad_filter"] is False
    assert custom_payload["condition_on_previous_text"] is True

    # 3. Invalid beam size rejected
    monkeypatch.setattr(sys, "argv", ["test_whisper.py", str(wav_path), "--beam-size", "0"])
    assert test_whisper.main() == 1


def test_postprocess_segments_preserves_marathi_and_timestamps() -> None:
    assert postprocess_segments([]) == []

    raw = [
        Segment(segment_id=1, start=0.0, end=0.0, text="शून्य कालावधी"),  # zero duration dropped
        Segment(segment_id=2, start=0.5, end=1.2, text="   ...   "),  # punctuation only dropped
        Segment(segment_id=3, start=1.5, end=1.65, text="हो"),  # <0.2s but 2 Devanagari chars -> kept
        Segment(segment_id=4, start=2.0, end=6.5, text="माझी गीता युगानुयुगे तुम्ही ऐकलीत।"),
        Segment(
            segment_id=5,
            start=10.0,
            end=32.0,
            text="वर्षानुवर्षे माझी उद्धवगीता अभ्यासलीत, माझ्या जीवनाची म्हणून एक कृष्णगीता आहे, ती मला कुणाला तरी सांगायची आहे.",
        ),
    ]

    cleaned = postprocess_segments(raw)
    assert [s.segment_id for s in cleaned] == list(range(1, len(cleaned) + 1))
    assert cleaned[0].text == "हो माझी गीता युगानुयुगे तुम्ही ऐकलीत।"
    assert cleaned[0].start == 1.5
    assert cleaned[0].end == 6.5

    # Long segment split without altering Marathi characters or total time span
    long_parts = cleaned[1:]
    assert len(long_parts) >= 2
    assert long_parts[0].start == 10.0
    assert long_parts[-1].end == 32.0
    rejoined = " ".join(p.text for p in long_parts)
    assert "उद्धवगीता" in rejoined
    assert "कृष्णगीता" in rejoined
    assert "सांगायची आहे." in rejoined

from pathlib import Path

import numpy as np
import soundfile as sf
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.core.database import Base, create_db_engine
from app.core.errors import TTSError, TranslationError
from app.models.dubbing_job import DubbingJob
from app.models.output_file import OutputFile
from app.models.project import Project
from app.services.dubbing_pipeline import DubbingPipeline
from app.services.transcription.base import Segment, Transcriber
from app.services.translation.base import Translator
from app.services.tts.base import PROJECT_SAMPLE_RATE, PROJECT_SUBTYPE, TTSProvider
from app.utils.media_utils import AudioStreamInfo, MediaInfo, VideoStreamInfo


class FakeTranscriber(Transcriber):
    def __init__(self, segments: list[Segment]) -> None:
        self._segments = segments
        self.calls = 0

    def transcribe(self, audio_path: Path, language: str = "mr") -> list[Segment]:
        self.calls += 1
        return [seg.model_copy() for seg in self._segments]


class FakeTranslator(Translator):
    def __init__(self, fail_languages: set[str] | None = None) -> None:
        self.fail_languages = fail_languages or set()
        self.calls: list[str] = []

    def translate(self, segments: list[Segment], src_lang: str, tgt_lang: str) -> list[Segment]:
        self.calls.append(tgt_lang)
        if tgt_lang in self.fail_languages:
            raise TranslationError(f"Simulated translation failure for {tgt_lang}")
        return [
            Segment(
                segment_id=s.segment_id,
                start=s.start,
                end=s.end,
                text=f"[{tgt_lang}] {s.text}",
            )
            for s in segments
        ]


class FakeTTSProvider(TTSProvider):
    def __init__(self, fail_texts: set[str] | None = None, duration_sec: float = 0.8) -> None:
        self.fail_texts = fail_texts or set()
        self.duration_sec = duration_sec
        self.calls: list[tuple[str, str]] = []

    def synthesize(self, text: str, language: str, out_path: Path, voice: str | None = None) -> float:
        self.calls.append((language, text))
        if any(token in text for token in self.fail_texts):
            raise TTSError(f"Simulated TTS failure for: {text}")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        n = int(round(self.duration_sec * PROJECT_SAMPLE_RATE))
        t = np.arange(n, dtype=np.float32) / float(PROJECT_SAMPLE_RATE)
        tone = 0.2 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
        sf.write(str(out_path), tone, PROJECT_SAMPLE_RATE, subtype=PROJECT_SUBTYPE)
        return self.duration_sec


def _make_fake_media_hooks(duration_sec: float = 6.0):
    extractor_calls = {"count": 0}

    def fake_extract(_video_path: Path, out_wav: Path, _ffmpeg_path: str = "ffmpeg") -> Path:
        extractor_calls["count"] += 1
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        n = int(round(duration_sec * 16000))
        sf.write(str(out_wav), np.zeros(n, dtype=np.float32), 16000, subtype="PCM_16")
        return out_wav

    def fake_merge(
        video_path: Path,
        audio_path: Path,
        out_mp4: Path,
        ffmpeg_path: str = "ffmpeg",
        ffprobe_path: str = "ffprobe",
    ) -> Path:
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        out_mp4.write_bytes(b"FAKE_MP4_HEADER_" + audio_path.name.encode("utf-8"))
        return out_mp4

    def fake_probe(
        file_path: Path,
        ffprobe_path: str = "ffprobe",
        max_duration_sec: int | None = None,
        require_video: bool = True,
        require_audio: bool = True,
    ) -> MediaInfo:
        return MediaInfo(
            duration_sec=duration_sec,
            video=VideoStreamInfo(codec="h264", width=320, height=240, fps=24.0),
            audio=AudioStreamInfo(codec="aac", sample_rate=24000, channels=1),
            video_stream_count=1,
            audio_stream_count=1,
        )

    return extractor_calls, fake_extract, fake_merge, fake_probe


def _setup_project(test_settings: Settings, duration_sec: float = 6.0) -> tuple[sessionmaker[Session], str]:
    from app.models import dubbing_job, output_file, project  # noqa: F401

    engine = create_db_engine(test_settings.resolved_database_url())
    Base.metadata.create_all(bind=engine)
    session_factory = sessionmaker(autocommit=False, autoflush=False, bind=engine, class_=Session)

    project_id = "proj_test01"
    upload_dir = test_settings.get_storage_dir("uploads", project_id, create=True)
    src_mp4 = upload_dir / "source.mp4"
    src_mp4.write_bytes(b"FAKE_SOURCE_MP4")

    with session_factory() as db:
        db.add(
            Project(
                project_id=project_id,
                original_filename="clip.mp4",
                original_file_path=str(src_mp4),
                source_language="mr",
                duration_sec=duration_sec,
                width=320,
                height=240,
                fps=24.0,
                has_audio=True,
                file_size_bytes=src_mp4.stat().st_size,
                status="uploaded",
            )
        )
        db.commit()

    return session_factory, project_id


def test_pipeline_end_to_end_caches_shared_prep_across_languages(test_settings: Settings) -> None:
    session_factory, project_id = _setup_project(test_settings, duration_sec=6.0)
    extractor_calls, fake_extract, fake_merge, fake_probe = _make_fake_media_hooks(6.0)
    segments = [
        Segment(segment_id=1, start=0.5, end=2.0, text="नमस्कार."),
        Segment(segment_id=2, start=2.5, end=4.5, text="आज हवामान छान आहे."),
    ]
    transcriber = FakeTranscriber(segments)
    translator = FakeTranslator()
    tts = FakeTTSProvider()

    pipeline = DubbingPipeline(
        settings=test_settings,
        session_factory=session_factory,
        transcriber=transcriber,
        translator=translator,
        tts_provider=tts,
        audio_extractor=fake_extract,
        video_merger=fake_merge,
        media_prober=fake_probe,
    )

    events_hi: list[tuple[str, int, str]] = []
    job_hi = pipeline.run(project_id, "hi", progress_callback=lambda s, p, st: events_hi.append((s, p, st)))
    job_en = pipeline.run(project_id, "en")

    assert job_hi.status == "completed"
    assert job_hi.progress == 100
    assert job_en.status == "completed"
    assert job_en.progress == 100

    # Shared prep ran only once across both target languages
    assert extractor_calls["count"] == 1
    assert transcriber.calls == 1
    assert translator.calls == ["hi", "en"]

    # Monotonic progress and expected step order
    progress_values = [p for _, p, _ in events_hi]
    assert progress_values == sorted(progress_values)
    assert progress_values[-1] == 100

    # Intermediate & output artifacts exist
    assert (test_settings.get_storage_dir("extracted_audio", project_id, create=False) / "audio.wav").exists()
    assert (test_settings.get_storage_dir("transcripts", project_id, create=False) / "transcript.json").exists()
    assert (test_settings.get_storage_dir("translations", project_id, create=False) / "translation_hi.json").exists()
    assert (test_settings.get_storage_dir("translations", project_id, create=False) / "translation_en.json").exists()
    assert (test_settings.get_storage_dir("generated_audio", project_id, create=False) / "dubbed_audio_hi.wav").exists()
    assert (test_settings.get_storage_dir("generated_audio", project_id, create=False) / "hi" / "sync_report.json").exists()
    assert (test_settings.get_storage_dir("outputs", project_id, create=False) / "output_hindi.mp4").exists()
    assert (test_settings.get_storage_dir("outputs", project_id, create=False) / "output_english.mp4").exists()

    with session_factory() as db:
        proj = db.scalar(select(Project).where(Project.project_id == project_id))
        assert proj is not None
        assert proj.status == "completed"
        outputs = list(db.scalars(select(OutputFile).where(OutputFile.project_id == project_id)).all())
        assert {o.target_language for o in outputs} == {"hi", "en"}


def test_pipeline_resumes_from_first_missing_artifact_after_failure(test_settings: Settings) -> None:
    session_factory, project_id = _setup_project(test_settings, duration_sec=6.0)
    extractor_calls, fake_extract, fake_merge, fake_probe = _make_fake_media_hooks(6.0)
    segments = [
        Segment(segment_id=1, start=0.5, end=2.0, text="पहिला भाग."),
        Segment(segment_id=2, start=2.5, end=4.5, text="दुसरा FAIL भाग."),
    ]
    transcriber = FakeTranscriber(segments)
    translator = FakeTranslator()
    failing_tts = FakeTTSProvider(fail_texts={"FAIL"})

    pipeline_1 = DubbingPipeline(
        settings=test_settings,
        session_factory=session_factory,
        transcriber=transcriber,
        translator=translator,
        tts_provider=failing_tts,
        audio_extractor=fake_extract,
        video_merger=fake_merge,
        media_prober=fake_probe,
    )

    # 1 of 2 segments fails = 50% > 30% -> full job failure
    failed_job = pipeline_1.run(project_id, "hi")
    assert failed_job.status == "failed"
    assert failed_job.error_message is not None
    assert "speech synthesis" in failed_job.error_message.lower()

    # Intermediate artifacts from earlier steps + segment_001.wav must be preserved
    seg1_wav = test_settings.get_storage_dir("generated_audio", project_id, create=False) / "hi" / "segment_001.wav"
    assert seg1_wav.exists()
    assert (test_settings.get_storage_dir("transcripts", project_id, create=False) / "transcript.json").exists()
    assert (test_settings.get_storage_dir("translations", project_id, create=False) / "translation_hi.json").exists()

    # Retry with healthy TTS provider and new counters
    transcriber_retry = FakeTranscriber(segments)
    translator_retry = FakeTranslator()
    healthy_tts = FakeTTSProvider()
    extractor_calls["count"] = 0

    pipeline_2 = DubbingPipeline(
        settings=test_settings,
        session_factory=session_factory,
        transcriber=transcriber_retry,
        translator=translator_retry,
        tts_provider=healthy_tts,
        audio_extractor=fake_extract,
        video_merger=fake_merge,
        media_prober=fake_probe,
    )
    resumed_job = pipeline_2.run(project_id, "hi")
    assert resumed_job.status == "completed"
    assert resumed_job.progress == 100
    assert resumed_job.error_message is None

    # Extraction, transcription, translation, and segment 1 were all skipped on resume!
    assert extractor_calls["count"] == 0
    assert transcriber_retry.calls == 0
    assert translator_retry.calls == []
    assert len(healthy_tts.calls) == 1  # only segment 2 synthesized


def test_pipeline_partial_warning_and_partial_project_completion(test_settings: Settings) -> None:
    session_factory, project_id = _setup_project(test_settings, duration_sec=10.0)
    _, fake_extract, fake_merge, fake_probe = _make_fake_media_hooks(10.0)
    # 4 segments: 1 fails -> 25% <= 30% -> partial_warning on hi; en fails at translation -> project partial
    segments = [
        Segment(segment_id=1, start=0.5, end=2.0, text="एक."),
        Segment(segment_id=2, start=2.2, end=4.0, text="दोन."),
        Segment(segment_id=3, start=4.2, end=6.0, text="तीन FAIL."),
        Segment(segment_id=4, start=6.2, end=8.0, text="चार."),
    ]
    pipeline = DubbingPipeline(
        settings=test_settings,
        session_factory=session_factory,
        transcriber=FakeTranscriber(segments),
        translator=FakeTranslator(fail_languages={"en"}),
        tts_provider=FakeTTSProvider(fail_texts={"FAIL"}),
        audio_extractor=fake_extract,
        video_merger=fake_merge,
        media_prober=fake_probe,
    )

    hi_job = pipeline.run(project_id, "hi")
    en_job = pipeline.run(project_id, "en")

    assert hi_job.status == "partial_warning"
    assert hi_job.progress == 100
    assert "partial warning" in (hi_job.error_message or "").lower()
    assert en_job.status == "failed"

    with session_factory() as db:
        proj = db.scalar(select(Project).where(Project.project_id == project_id))
        assert proj is not None
        assert proj.status == "partial"
        jobs = list(db.scalars(select(DubbingJob).where(DubbingJob.project_id == project_id)).all())
        assert len(jobs) == 2
        outputs = list(db.scalars(select(OutputFile).where(OutputFile.project_id == project_id)).all())
        assert len(outputs) == 1
        assert outputs[0].target_language == "hi"

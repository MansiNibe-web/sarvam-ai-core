from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import soundfile as sf
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings, get_settings
from app.core.database import SessionLocal
from app.core.errors import (
    AppError,
    AudioExtractionError,
    MediaValidationError,
    MergeError,
    ProjectNotFoundError,
    SyncError,
    TTSError,
    TranscriptionError,
    TranslationError,
    UnsupportedLanguageError,
)
from app.core.logging import get_logger, log_context
from app.models.dubbing_job import DubbingJob
from app.models.output_file import OutputFile
from app.models.project import Project
from app.services.audio_service import extract_audio
from app.services.sync_service import synchronize_audio
from app.services.transcription.base import (
    Segment,
    Transcriber,
    load_segments_json,
    save_segments_json,
)
from app.services.transcription.faster_whisper_impl import FasterWhisperTranscriber
from app.services.translation.base import Translator
from app.services.translation.indictrans2_impl import IndicTrans2Translator
from app.services.tts.base import PROJECT_SAMPLE_RATE, TTSProvider, write_silence_wav
from app.services.tts.factory import get_tts_provider
from app.services.video_service import merge_audio_video
from app.utils.media_utils import MediaInfo, probe_media
from app.utils.text_utils import clean_tts_text

logger = get_logger(__name__)

ProgressCallback = Callable[[str, int, str], None]

_PROJECT_PREP_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()

_LANGUAGE_OUTPUT_NAMES: dict[str, str] = {
    "hi": "hindi",
    "en": "english",
    "mr": "marathi",
}

_COMPLETED_JOB_STATUSES = frozenset({"completed", "partial_warning"})
_ACTIVE_JOB_STATUSES = frozenset(
    {
        "queued",
        "extracting_audio",
        "transcribing",
        "translating",
        "generating_speech",
        "synchronizing_audio",
        "merging_video",
    }
)


def _get_project_lock(project_id: str) -> threading.Lock:
    with _LOCKS_GUARD:
        lock = _PROJECT_PREP_LOCKS.get(project_id)
        if lock is None:
            lock = threading.Lock()
            _PROJECT_PREP_LOCKS[project_id] = lock
        return lock


def aggregate_project_status(job_statuses: list[str]) -> str:
    """Compute project-level status from per-language DubbingJob statuses."""
    if not job_statuses:
        return "uploaded"

    normalized = [s.strip().lower() for s in job_statuses]
    if any(s in _ACTIVE_JOB_STATUSES for s in normalized):
        return "processing"

    completed_count = sum(1 for s in normalized if s in _COMPLETED_JOB_STATUSES)
    failed_count = sum(1 for s in normalized if s == "failed")
    total = len(normalized)

    if completed_count == total:
        return "completed"
    if failed_count == total:
        return "failed"
    if completed_count > 0 and failed_count > 0:
        return "partial"
    if completed_count > 0:
        return "completed"
    return "failed"


def format_pipeline_error(exc: Exception) -> str:
    """Map domain and unexpected exceptions to readable, user-facing error text."""
    if isinstance(exc, AudioExtractionError):
        return f"Audio extraction error: {exc.message}"
    if isinstance(exc, TranscriptionError):
        return f"Transcription error: {exc.message}"
    if isinstance(exc, TranslationError):
        return f"Translation error: {exc.message}"
    if isinstance(exc, TTSError):
        return f"Speech synthesis error: {exc.message}"
    if isinstance(exc, SyncError):
        return f"Audio synchronization error: {exc.message}"
    if isinstance(exc, MergeError):
        return f"Video merge error: {exc.message}"
    if isinstance(exc, MediaValidationError):
        return f"Media validation error: {exc.message}"
    if isinstance(exc, UnsupportedLanguageError):
        return f"Unsupported language: {exc.message}"
    if isinstance(exc, AppError):
        return exc.message
    return f"Unexpected pipeline error ({type(exc).__name__}): {exc}"


def output_filename_for_language(target_language: str) -> str:
    """Return canonical output MP4 filename for a target language."""
    lang = target_language.strip().lower()
    label = _LANGUAGE_OUTPUT_NAMES.get(lang, lang)
    return f"output_{label}.mp4"


def _is_valid_wav(wav_path: Path, expected_sr: int | None = None, expected_duration: float | None = None) -> bool:
    if not wav_path.exists() or wav_path.stat().st_size == 0:
        return False
    try:
        info = sf.info(str(wav_path))
        if info.duration <= 0 or info.channels != 1:
            return False
        if expected_sr is not None and info.samplerate != expected_sr:
            return False
        if expected_duration is not None and abs(info.duration - expected_duration) > 0.25:
            return False
        return True
    except Exception:
        return False


def _is_valid_segments_json(json_path: Path, min_count: int = 1) -> list[Segment] | None:
    if not json_path.exists() or json_path.stat().st_size == 0:
        return None
    try:
        segments = load_segments_json(json_path)
        if len(segments) < min_count:
            return None
        return segments
    except Exception:
        return None


class DubbingPipeline:
    """Orchestrates end-to-end dubbing for a project and target language with idempotent artifacts."""

    def __init__(
        self,
        settings: Settings | None = None,
        session_factory: sessionmaker[Session] | None = None,
        transcriber: Transcriber | None = None,
        translator: Translator | None = None,
        tts_provider: TTSProvider | None = None,
        audio_extractor: Callable[[Path, Path, str], Path] = extract_audio,
        video_merger: Callable[..., Path] = merge_audio_video,
        media_prober: Callable[..., MediaInfo] = probe_media,
    ) -> None:
        self.settings = settings or get_settings()
        self.session_factory = session_factory or SessionLocal
        self._transcriber = transcriber
        self._translator = translator
        self._tts_provider = tts_provider
        self._audio_extractor = audio_extractor
        self._video_merger = video_merger
        self._media_prober = media_prober

    def _get_transcriber(self) -> Transcriber:
        if self._transcriber is None:
            self._transcriber = FasterWhisperTranscriber(settings=self.settings)
        return self._transcriber

    def _get_translator(self) -> Translator:
        if self._translator is None:
            provider = self.settings.TRANSLATION_PROVIDER.strip().lower()
            if provider != "indictrans2":
                raise TranslationError(f"Unsupported translation provider '{provider}'.")
            self._translator = IndicTrans2Translator(settings=self.settings)
        return self._translator

    def _get_tts_provider(self) -> TTSProvider:
        if self._tts_provider is None:
            self._tts_provider = get_tts_provider(settings=self.settings)
        return self._tts_provider

    def _update_job(
        self,
        db: Session,
        job: DubbingJob,
        *,
        status: str | None = None,
        current_step: str | None = None,
        progress: int | None = None,
        error_message: str | None = None,
        clear_error: bool = False,
        started_at: datetime | None = None,
        completed_at: datetime | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> None:
        if status is not None:
            job.status = status
        if current_step is not None:
            job.current_step = current_step
        if progress is not None:
            job.progress = max(0, min(100, int(progress)))
        if clear_error:
            job.error_message = None
        elif error_message is not None:
            job.error_message = error_message
        if started_at is not None and job.started_at is None:
            job.started_at = started_at
        if completed_at is not None:
            job.completed_at = completed_at
        db.commit()

        if progress_callback is not None:
            progress_callback(job.current_step or job.status, job.progress, job.status)

    def _refresh_project_status(self, db: Session, project: Project) -> str:
        jobs = list(
            db.scalars(select(DubbingJob).where(DubbingJob.project_id == project.project_id)).all()
        )
        new_status = aggregate_project_status([j.status for j in jobs])
        project.status = new_status
        if new_status == "failed":
            failed_msgs = [
                f"{j.target_language}: {j.error_message}"
                for j in jobs
                if j.status == "failed" and j.error_message
            ]
            project.error_message = "; ".join(failed_msgs) if failed_msgs else "All dubbing jobs failed."
        elif new_status == "partial":
            failed_langs = [j.target_language for j in jobs if j.status == "failed"]
            project.error_message = f"Partial completion; failed target(s): {', '.join(failed_langs)}."
        else:
            project.error_message = None
        db.commit()
        return new_status

    def _run_shared_prep(
        self,
        db: Session,
        project: Project,
        job: DubbingJob,
        progress_callback: ProgressCallback | None,
    ) -> tuple[Path, list[Segment]]:
        """Run shared audio extraction and transcription under a per-project lock."""
        extracted_dir = self.settings.get_storage_dir("extracted_audio", project.project_id, create=True)
        extracted_wav = extracted_dir / "audio.wav"
        transcript_dir = self.settings.get_storage_dir("transcripts", project.project_id, create=True)
        transcript_json = transcript_dir / "transcript.json"

        with _get_project_lock(project.project_id):
            # Step 1: extracting_audio (0-10)
            with log_context(project_id=project.project_id, job_id=str(job.id), step="extracting_audio"):
                self._update_job(
                    db,
                    job,
                    status="extracting_audio",
                    current_step="extracting_audio",
                    progress=2,
                    progress_callback=progress_callback,
                )
                t0 = time.perf_counter()
                if _is_valid_wav(extracted_wav, expected_sr=16000):
                    logger.info(
                        "Skipping audio extraction; valid WAV exists: %s",
                        extracted_wav.name,
                        extra={"duration_ms": round((time.perf_counter() - t0) * 1000, 2)},
                    )
                else:
                    self._audio_extractor(
                        Path(project.original_file_path),
                        extracted_wav,
                        self.settings.FFMPEG_PATH,
                    )
                    if not _is_valid_wav(extracted_wav, expected_sr=16000):
                        raise AudioExtractionError("Extracted audio WAV failed validation.")
                    logger.info(
                        "Completed audio extraction",
                        extra={"duration_ms": round((time.perf_counter() - t0) * 1000, 2)},
                    )
                self._update_job(
                    db,
                    job,
                    status="extracting_audio",
                    current_step="extracting_audio",
                    progress=10,
                    progress_callback=progress_callback,
                )

            # Step 2: transcribing (10-35)
            with log_context(project_id=project.project_id, job_id=str(job.id), step="transcribing"):
                self._update_job(
                    db,
                    job,
                    status="transcribing",
                    current_step="transcribing",
                    progress=15,
                    progress_callback=progress_callback,
                )
                t0 = time.perf_counter()
                cached_segments = _is_valid_segments_json(transcript_json, min_count=1)
                if cached_segments is not None:
                    segments = cached_segments
                    logger.info(
                        "Skipping transcription; valid transcript.json exists (%d segments)",
                        len(segments),
                        extra={"duration_ms": round((time.perf_counter() - t0) * 1000, 2)},
                    )
                else:
                    transcriber = self._get_transcriber()
                    segments = transcriber.transcribe(extracted_wav, project.source_language)
                    if not segments:
                        raise TranscriptionError("Transcription produced no speech segments.")
                    save_segments_json(
                        segments,
                        transcript_json,
                        metadata={
                            "project_id": project.project_id,
                            "language": project.source_language,
                        },
                    )
                    logger.info(
                        "Completed transcription (%d segments)",
                        len(segments),
                        extra={"duration_ms": round((time.perf_counter() - t0) * 1000, 2)},
                    )
                self._update_job(
                    db,
                    job,
                    status="transcribing",
                    current_step="transcribing",
                    progress=35,
                    progress_callback=progress_callback,
                )

        return extracted_wav, segments

    def run(
        self,
        project_id: str,
        target_language: str,
        progress_callback: ProgressCallback | None = None,
    ) -> DubbingJob:
        """Execute (or resume) the dubbing pipeline for a single (project_id, target_language)."""
        tgt_lang = target_language.strip().lower()
        db = self.session_factory()
        try:
            project = db.scalar(select(Project).where(Project.project_id == project_id))
            if project is None:
                raise ProjectNotFoundError(project_id)

            job = db.scalar(
                select(DubbingJob).where(
                    DubbingJob.project_id == project_id,
                    DubbingJob.target_language == tgt_lang,
                )
            )
            if job is None:
                job = DubbingJob(
                    project_id=project_id,
                    target_language=tgt_lang,
                    status="queued",
                    current_step="queued",
                    progress=0,
                )
                db.add(job)
                db.commit()
                db.refresh(job)

            self._update_job(
                db,
                job,
                status="queued",
                current_step="queued",
                progress=0,
                clear_error=True,
                started_at=datetime.now(timezone.utc),
                progress_callback=progress_callback,
            )
            job.completed_at = None
            project.status = "processing"
            db.commit()

            try:
                _wav_path, transcript_segments = self._run_shared_prep(
                    db, project, job, progress_callback
                )

                # Step 3: translating (35-55)
                translation_dir = self.settings.get_storage_dir("translations", project_id, create=True)
                translation_json = translation_dir / f"translation_{tgt_lang}.json"
                with log_context(project_id=project_id, job_id=str(job.id), step="translating"):
                    self._update_job(
                        db,
                        job,
                        status="translating",
                        current_step="translating",
                        progress=40,
                        progress_callback=progress_callback,
                    )
                    t0 = time.perf_counter()
                    cached_trans = _is_valid_segments_json(
                        translation_json, min_count=len(transcript_segments)
                    )
                    if cached_trans is not None and len(cached_trans) == len(transcript_segments):
                        translated_segments = cached_trans
                        logger.info(
                            "Skipping translation (%s); valid artifact exists",
                            tgt_lang,
                            extra={"duration_ms": round((time.perf_counter() - t0) * 1000, 2)},
                        )
                    else:
                        translator = self._get_translator()
                        translated_segments = translator.translate(
                            transcript_segments,
                            project.source_language,
                            tgt_lang,
                        )
                        if len(translated_segments) != len(transcript_segments):
                            raise TranslationError(
                                f"Translator returned {len(translated_segments)} segments; "
                                f"expected {len(transcript_segments)}."
                            )
                        save_segments_json(
                            translated_segments,
                            translation_json,
                            metadata={
                                "project_id": project_id,
                                "source_language": project.source_language,
                                "target_language": tgt_lang,
                            },
                        )
                        logger.info(
                            "Completed translation (%s, %d segments)",
                            tgt_lang,
                            len(translated_segments),
                            extra={"duration_ms": round((time.perf_counter() - t0) * 1000, 2)},
                        )
                    self._update_job(
                        db,
                        job,
                        status="translating",
                        current_step="translating",
                        progress=55,
                        progress_callback=progress_callback,
                    )

                # Step 4: generating_speech (55-85)
                lang_audio_dir = self.settings.get_storage_dir("generated_audio", project_id, create=True) / tgt_lang
                lang_audio_dir.mkdir(parents=True, exist_ok=True)
                manifest_path = lang_audio_dir / "tts_manifest.json"
                segment_audio_paths: dict[int, Path] = {}
                tts_partial_warning: str | None = None

                with log_context(project_id=project_id, job_id=str(job.id), step="generating_speech"):
                    self._update_job(
                        db,
                        job,
                        status="generating_speech",
                        current_step="generating_speech",
                        progress=55,
                        progress_callback=progress_callback,
                    )
                    t0 = time.perf_counter()
                    previous_failed_ids: set[int] = set()
                    if manifest_path.exists():
                        try:
                            prev_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                            previous_failed_ids = {
                                int(item["segment_id"])
                                for item in prev_manifest.get("failed_segments", [])
                                if "segment_id" in item
                            }
                        except Exception:
                            previous_failed_ids = set()

                    tts_provider = self._get_tts_provider()
                    failed_segments: list[dict[str, Any]] = []
                    total_segs = len(translated_segments)

                    for idx, seg in enumerate(translated_segments):
                        seg_wav = lang_audio_dir / f"segment_{seg.segment_id:03d}.wav"
                        segment_audio_paths[seg.segment_id] = seg_wav

                        if seg.segment_id not in previous_failed_ids and _is_valid_wav(
                            seg_wav, expected_sr=PROJECT_SAMPLE_RATE
                        ):
                            prog = 55 + int(round(30 * (idx + 1) / max(1, total_segs)))
                            self._update_job(
                                db,
                                job,
                                status="generating_speech",
                                current_step="generating_speech",
                                progress=prog,
                                progress_callback=progress_callback,
                            )
                            continue

                        cleaned = clean_tts_text(seg.text, language=tgt_lang)
                        if not cleaned:
                            write_silence_wav(seg_wav, duration_sec=max(0.25, seg.duration))
                        else:
                            last_err: Exception | None = None
                            succeeded = False
                            for attempt in range(1, 4):
                                try:
                                    tts_provider.synthesize(cleaned, tgt_lang, seg_wav)
                                    if not _is_valid_wav(seg_wav, expected_sr=PROJECT_SAMPLE_RATE):
                                        raise TTSError(f"Segment {seg.segment_id} produced invalid WAV.")
                                    succeeded = True
                                    break
                                except Exception as exc:
                                    last_err = exc
                                    if attempt < 3:
                                        time.sleep(0.25 * attempt)

                            if not succeeded:
                                failed_segments.append(
                                    {
                                        "segment_id": seg.segment_id,
                                        "error": str(last_err or "TTS failed"),
                                    }
                                )
                                write_silence_wav(seg_wav, duration_sec=max(0.25, seg.duration))

                        prog = 55 + int(round(30 * (idx + 1) / max(1, total_segs)))
                        self._update_job(
                            db,
                            job,
                            status="generating_speech",
                            current_step="generating_speech",
                            progress=prog,
                            progress_callback=progress_callback,
                        )

                    failed_count = len(failed_segments)
                    manifest = {
                        "project_id": project_id,
                        "target_language": tgt_lang,
                        "total_segments": total_segs,
                        "succeeded_count": total_segs - failed_count,
                        "failed_count": failed_count,
                        "failed_segments": failed_segments,
                        "partial_warning": failed_count > 0,
                    }
                    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

                    if total_segs > 0 and (failed_count / total_segs) > 0.30:
                        raise TTSError(
                            f"TTS failed for {failed_count}/{total_segs} segments (>30% threshold)."
                        )
                    if failed_count > 0:
                        tts_partial_warning = (
                            f"Partial warning: {failed_count}/{total_segs} TTS segments failed "
                            "and were replaced with silence."
                        )
                        logger.warning(tts_partial_warning)

                    logger.info(
                        "Completed speech synthesis (%d/%d succeeded)",
                        total_segs - failed_count,
                        total_segs,
                        extra={"duration_ms": round((time.perf_counter() - t0) * 1000, 2)},
                    )

                # Step 5: synchronizing_audio (85-93)
                gen_root = self.settings.get_storage_dir("generated_audio", project_id, create=True)
                dubbed_wav = gen_root / f"dubbed_audio_{tgt_lang}.wav"
                sync_report_path = lang_audio_dir / "sync_report.json"

                with log_context(project_id=project_id, job_id=str(job.id), step="synchronizing_audio"):
                    self._update_job(
                        db,
                        job,
                        status="synchronizing_audio",
                        current_step="synchronizing_audio",
                        progress=86,
                        progress_callback=progress_callback,
                    )
                    t0 = time.perf_counter()
                    if _is_valid_wav(
                        dubbed_wav,
                        expected_sr=PROJECT_SAMPLE_RATE,
                        expected_duration=project.duration_sec,
                    ) and sync_report_path.exists():
                        logger.info(
                            "Skipping audio sync; valid %s exists",
                            dubbed_wav.name,
                            extra={"duration_ms": round((time.perf_counter() - t0) * 1000, 2)},
                        )
                    else:
                        synchronize_audio(
                            segments=translated_segments,
                            segment_audio_paths=segment_audio_paths,
                            video_duration_sec=project.duration_sec,
                            out_wav=dubbed_wav,
                            report_path=sync_report_path,
                            sample_rate=PROJECT_SAMPLE_RATE,
                            max_speedup_factor=self.settings.MAX_SPEEDUP_FACTOR,
                            ffmpeg_path=self.settings.FFMPEG_PATH,
                            project_id=project_id,
                            target_language=tgt_lang,
                        )
                    self._update_job(
                        db,
                        job,
                        status="synchronizing_audio",
                        current_step="synchronizing_audio",
                        progress=93,
                        progress_callback=progress_callback,
                    )

                # Step 6: merging_video (93-100)
                output_dir = self.settings.get_storage_dir("outputs", project_id, create=True)
                out_mp4 = output_dir / output_filename_for_language(tgt_lang)

                with log_context(project_id=project_id, job_id=str(job.id), step="merging_video"):
                    self._update_job(
                        db,
                        job,
                        status="merging_video",
                        current_step="merging_video",
                        progress=95,
                        progress_callback=progress_callback,
                    )
                    t0 = time.perf_counter()
                    merged_valid = False
                    if out_mp4.exists() and out_mp4.stat().st_size > 0:
                        try:
                            existing_info = self._media_prober(
                                file_path=out_mp4,
                                ffprobe_path=self.settings.FFPROBE_PATH,
                                require_video=True,
                                require_audio=True,
                            )
                            if (
                                existing_info.video_stream_count == 1
                                and existing_info.audio_stream_count == 1
                                and abs(existing_info.duration_sec - project.duration_sec) <= 0.5
                            ):
                                merged_valid = True
                        except Exception:
                            merged_valid = False

                    if not merged_valid:
                        self._video_merger(
                            video_path=Path(project.original_file_path),
                            audio_path=dubbed_wav,
                            out_mp4=out_mp4,
                            ffmpeg_path=self.settings.FFMPEG_PATH,
                            ffprobe_path=self.settings.FFPROBE_PATH,
                        )

                    out_info = self._media_prober(
                        file_path=out_mp4,
                        ffprobe_path=self.settings.FFPROBE_PATH,
                        require_video=True,
                        require_audio=True,
                    )
                    logger.info(
                        "Completed video merge -> %s",
                        out_mp4.name,
                        extra={"duration_ms": round((time.perf_counter() - t0) * 1000, 2)},
                    )

                existing_output = db.scalar(
                    select(OutputFile).where(
                        OutputFile.project_id == project_id,
                        OutputFile.target_language == tgt_lang,
                    )
                )
                file_size = out_mp4.stat().st_size
                if existing_output is None:
                    db.add(
                        OutputFile(
                            project_id=project_id,
                            target_language=tgt_lang,
                            file_path=str(out_mp4),
                            file_size_bytes=file_size,
                            duration_sec=out_info.duration_sec,
                        )
                    )
                else:
                    existing_output.file_path = str(out_mp4)
                    existing_output.file_size_bytes = file_size
                    existing_output.duration_sec = out_info.duration_sec

                final_job_status = "partial_warning" if tts_partial_warning else "completed"
                self._update_job(
                    db,
                    job,
                    status=final_job_status,
                    current_step=final_job_status,
                    progress=100,
                    error_message=tts_partial_warning,
                    completed_at=datetime.now(timezone.utc),
                    progress_callback=progress_callback,
                )
                self._refresh_project_status(db, project)
                db.refresh(job)
                return job

            except Exception as exc:
                friendly = format_pipeline_error(exc)
                logger.exception(
                    "Pipeline job failed for project=%s lang=%s: %s",
                    project_id,
                    tgt_lang,
                    friendly,
                )
                self._update_job(
                    db,
                    job,
                    status="failed",
                    error_message=friendly,
                    completed_at=datetime.now(timezone.utc),
                    progress_callback=progress_callback,
                )
                self._refresh_project_status(db, project)
                db.refresh(job)
                return job
        finally:
            db.close()

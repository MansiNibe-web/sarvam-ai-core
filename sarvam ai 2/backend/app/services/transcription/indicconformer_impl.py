from __future__ import annotations

import gc
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from app.core.config import Settings, get_settings
from app.core.errors import TranscriptionError
from app.core.logging import get_logger
from app.services.transcription.base import (
    Segment,
    Transcriber,
    postprocess_segments,
    save_segments_json,
)

logger = get_logger(__name__)

TARGET_SAMPLE_RATE = 16000
DEFAULT_VAD_MIN_SPEECH_MS = 250
DEFAULT_VAD_MIN_SILENCE_MS = 500
DEFAULT_VAD_SPEECH_PAD_MS = 200
DEFAULT_MERGE_GAP_SEC = 0.8
DEFAULT_MIN_CHUNK_SEC = 0.3

_MODEL_CACHE: dict[tuple[str, str], Any] = {}
_MODEL_LOCK = threading.Lock()


def unload_indicconformer_models() -> None:
    """Release cached IndicConformer models and reclaim CUDA memory."""
    with _MODEL_LOCK:
        models = list(_MODEL_CACHE.values())
        _MODEL_CACHE.clear()
        for model in models:
            del model

    gc.collect()
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _get_indicconformer_model(model_id: str, device: str, hf_token: str | None) -> Any:
    """Lazy-load and cache an AI4Bharat IndicConformer model singleton."""
    cache_key = (model_id, device)
    with _MODEL_LOCK:
        cached = _MODEL_CACHE.get(cache_key)
        if cached is not None:
            return cached

        try:
            import torch  # noqa: F401  # type: ignore[import-not-found]
            from transformers import AutoModel  # type: ignore[import-not-found]
        except ImportError as exc:
            raise TranscriptionError(
                "IndicConformer dependencies (torch, transformers) are not installed. "
                "Install them with: pip install torch transformers soundfile (see backend/requirements-ai.txt)."
            ) from exc

        token = hf_token.strip() if hf_token and hf_token.strip() else None
        try:
            logger.info(
                "Loading IndicConformer model '%s' (device=%s)",
                model_id,
                device,
                extra={"model": model_id},
            )
            load_kwargs: dict[str, Any] = {"trust_remote_code": True}
            if token is not None:
                load_kwargs["token"] = token
            model = AutoModel.from_pretrained(model_id, **load_kwargs)
            model = model.to(device)
            model.eval()
        except Exception as exc:
            raise TranscriptionError(
                f"Failed to load IndicConformer model '{model_id}' on device '{device}': {exc}"
            ) from exc

        _MODEL_CACHE[cache_key] = model
        return model


def _load_mono_16k_audio(audio_path: Path) -> tuple[np.ndarray, int]:
    """Load audio as a 1D float32 numpy array at 16 kHz."""
    if not audio_path.exists():
        raise TranscriptionError(f"Audio file for transcription not found: {audio_path}")

    try:
        audio, sample_rate = sf.read(str(audio_path), dtype="float32")
    except Exception as exc:
        raise TranscriptionError(f"Failed to read audio file '{audio_path}': {exc}") from exc

    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    audio = np.asarray(audio, dtype=np.float32)

    if sample_rate != TARGET_SAMPLE_RATE and len(audio) > 0:
        try:
            import librosa  # type: ignore[import-not-found]

            audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=TARGET_SAMPLE_RATE).astype(
                np.float32
            )
            sample_rate = TARGET_SAMPLE_RATE
        except ImportError as exc:
            raise TranscriptionError(
                f"Expected {TARGET_SAMPLE_RATE} Hz audio, got {sample_rate} Hz and librosa is missing. "
                "Install with: pip install librosa"
            ) from exc
        except Exception as exc:
            raise TranscriptionError(
                f"Failed to resample audio from {sample_rate} Hz to {TARGET_SAMPLE_RATE} Hz: {exc}"
            ) from exc

    return np.ascontiguousarray(audio, dtype=np.float32), TARGET_SAMPLE_RATE


def _find_lowest_energy_split_sec(
    audio: np.ndarray | None,
    sample_rate: int,
    start_sec: float,
    end_sec: float,
    max_chunk_sec: float,
    min_chunk_sec: float,
) -> float:
    """Find the lowest-RMS-energy split timestamp near start_sec + max_chunk_sec."""
    limit_sec = min(end_sec, start_sec + max_chunk_sec)
    search_window_sec = min(5.0, max_chunk_sec * 0.25)
    search_start_sec = max(start_sec + min_chunk_sec, limit_sec - search_window_sec)
    search_end_sec = min(limit_sec, end_sec - min_chunk_sec) if (end_sec - start_sec) >= 2 * min_chunk_sec else limit_sec
    if search_end_sec <= search_start_sec:
        search_start_sec = min(start_sec + min_chunk_sec, limit_sec)
        search_end_sec = limit_sec

    if audio is None or len(audio) == 0:
        return round(limit_sec, 3)

    lo_idx = max(0, int(round(search_start_sec * sample_rate)))
    hi_idx = min(len(audio), int(round(search_end_sec * sample_rate)))
    if hi_idx <= lo_idx:
        return round(limit_sec, 3)

    segment = audio[lo_idx:hi_idx]
    win_samples = max(1, int(round(0.05 * sample_rate)))
    hop_samples = max(1, int(round(0.01 * sample_rate)))

    if len(segment) <= win_samples:
        return round(limit_sec, 3)

    best_rms: float | None = None
    max_rms = -1.0
    best_center = hi_idx

    for offset in range(0, len(segment) - win_samples + 1, hop_samples):
        frame = segment[offset : offset + win_samples]
        rms = float(np.sqrt(np.mean(frame * frame)))
        if rms > max_rms:
            max_rms = rms
        if best_rms is None or rms < best_rms:
            best_rms = rms
            best_center = lo_idx + offset + (win_samples // 2)

    # If the search window has completely uniform energy (e.g. digital silence), split at the upper limit.
    if best_rms is None or abs(max_rms - best_rms) < 1e-7:
        return round(limit_sec, 3)

    split_sec = best_center / float(sample_rate)
    split_sec = max(start_sec + min_chunk_sec, min(limit_sec, split_sec))
    return round(split_sec, 3)


def chunk_vad_regions(
    regions: list[tuple[float, float]],
    audio: np.ndarray | None = None,
    sample_rate: int = TARGET_SAMPLE_RATE,
    max_chunk_sec: float = 20.0,
    merge_gap_sec: float = DEFAULT_MERGE_GAP_SEC,
    min_chunk_sec: float = DEFAULT_MIN_CHUNK_SEC,
) -> list[tuple[float, float]]:
    """Convert raw VAD speech regions into bounded, clean chunks.

    1. Sort and sanitize valid ``(start_sec, end_sec)`` regions.
    2. Merge adjacent regions separated by ``< merge_gap_sec`` while the merged span stays
       ``<= max_chunk_sec``.
    3. Split any region still longer than ``max_chunk_sec`` at its lowest-energy point near the limit.
    4. Drop chunks shorter than ``min_chunk_sec``.
    """
    if max_chunk_sec <= 0:
        raise ValueError(f"max_chunk_sec must be > 0 (got {max_chunk_sec})")

    max_audio_sec = (len(audio) / float(sample_rate)) if (audio is not None and sample_rate > 0) else None
    cleaned: list[tuple[float, float]] = []
    for raw_start, raw_end in regions:
        start = max(0.0, float(raw_start))
        end = float(raw_end)
        if max_audio_sec is not None:
            end = min(end, max_audio_sec)
        if end > start:
            cleaned.append((round(start, 3), round(end, 3)))

    if not cleaned:
        return []

    cleaned.sort(key=lambda pair: (pair[0], pair[1]))

    # Merge nearby speech regions while staying within max_chunk_sec.
    merged: list[tuple[float, float]] = [cleaned[0]]
    for start, end in cleaned[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            if (max(prev_end, end) - prev_start) <= max_chunk_sec:
                merged[-1] = (prev_start, max(prev_end, end))
                continue
        gap = start - prev_end
        if gap < merge_gap_sec and (end - prev_start) <= max_chunk_sec:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))

    # Split any chunk still exceeding max_chunk_sec at its lowest-energy point near the limit.
    bounded: list[tuple[float, float]] = []
    for start, end in merged:
        cursor = start
        while (end - cursor) > max_chunk_sec + 1e-6:
            split_sec = _find_lowest_energy_split_sec(
                audio=audio,
                sample_rate=sample_rate,
                start_sec=cursor,
                end_sec=end,
                max_chunk_sec=max_chunk_sec,
                min_chunk_sec=min_chunk_sec,
            )
            if split_sec <= cursor:
                split_sec = round(min(end, cursor + max_chunk_sec), 3)
            bounded.append((round(cursor, 3), round(split_sec, 3)))
            cursor = split_sec
        if end > cursor:
            bounded.append((round(cursor, 3), round(end, 3)))

    return [
        (round(start, 3), round(end, 3))
        for start, end in bounded
        if (end - start) >= min_chunk_sec - 1e-6
    ]


def _detect_speech_regions(
    audio: np.ndarray,
    sample_rate: int,
    min_speech_ms: int,
    min_silence_ms: int,
    speech_pad_ms: int,
) -> list[tuple[float, float]]:
    """Detect speech regions in seconds using faster-whisper's bundled Silero VAD."""
    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps  # type: ignore[import-not-found]
    except ImportError as exc:
        raise TranscriptionError(
            "faster-whisper (needed for Silero VAD speech chunking) is not installed. "
            "Install with: pip install faster-whisper"
        ) from exc

    try:
        vad_options = VadOptions(
            min_speech_duration_ms=min_speech_ms,
            min_silence_duration_ms=min_silence_ms,
            speech_pad_ms=speech_pad_ms,
        )
        speech_timestamps = get_speech_timestamps(
            audio,
            vad_options=vad_options,
            sampling_rate=sample_rate,
        )
    except Exception as exc:
        raise TranscriptionError(f"Silero VAD speech detection failed: {exc}") from exc

    return [
        (float(item["start"]) / float(sample_rate), float(item["end"]) / float(sample_rate))
        for item in speech_timestamps
        if float(item["end"]) > float(item["start"])
    ]


class IndicConformerTranscriber(Transcriber):
    """Speech-to-text implementation backed by AI4Bharat IndicConformer + Silero VAD chunking."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.last_chunk_count: int = 0
        self.last_device: str = self.settings.resolve_device()
        self.last_metadata: dict[str, Any] = {}

    def unload(self) -> None:
        """Release cached IndicConformer model(s) and free CUDA memory."""
        unload_indicconformer_models()

    def transcribe(
        self,
        audio_path: Path,
        language: str = "mr",
        project_id: str | None = None,
    ) -> list[Segment]:
        """Transcribe audio using Silero VAD chunking followed by IndicConformer inference."""
        start_ts = time.perf_counter()
        audio, sample_rate = _load_mono_16k_audio(audio_path)
        audio_duration_sec = round(len(audio) / float(sample_rate), 3) if len(audio) > 0 else 0.0

        device = self.settings.resolve_device()
        self.last_device = device
        model_id = self.settings.INDICCONFORMER_MODEL_ID
        decoding = self.settings.INDICCONFORMER_DECODING.strip().lower() or "ctc"
        forced_lang = (language or "").strip().lower() or "mr"
        max_chunk_sec = float(self.settings.INDICCONFORMER_MAX_CHUNK_SEC)

        if len(audio) == 0:
            self.last_chunk_count = 0
            self.last_metadata = {
                "provider": "indicconformer",
                "model": model_id,
                "device": device,
                "decoding": decoding,
                "num_chunks": 0,
            }
            return []

        raw_regions = _detect_speech_regions(
            audio=audio,
            sample_rate=sample_rate,
            min_speech_ms=int(self.settings.INDICCONFORMER_VAD_MIN_SPEECH_MS),
            min_silence_ms=int(self.settings.INDICCONFORMER_VAD_MIN_SILENCE_MS),
            speech_pad_ms=int(self.settings.INDICCONFORMER_VAD_SPEECH_PAD_MS),
        )
        chunks = chunk_vad_regions(
            regions=raw_regions,
            audio=audio,
            sample_rate=sample_rate,
            max_chunk_sec=max_chunk_sec,
            merge_gap_sec=DEFAULT_MERGE_GAP_SEC,
            min_chunk_sec=DEFAULT_MIN_CHUNK_SEC,
        )
        self.last_chunk_count = len(chunks)

        if not chunks:
            duration_ms = round((time.perf_counter() - start_ts) * 1000, 2)
            self.last_metadata = {
                "provider": "indicconformer",
                "model": model_id,
                "device": device,
                "decoding": decoding,
                "num_chunks": 0,
            }
            logger.info(
                "IndicConformer found 0 speech chunks after VAD",
                extra={
                    "model": model_id,
                    "device": device,
                    "num_chunks": 0,
                    "audio_duration_sec": audio_duration_sec,
                    "duration_ms": duration_ms,
                    **({"project_id": project_id, "step": "transcribing"} if project_id else {}),
                },
            )
            return []

        model = _get_indicconformer_model(
            model_id=model_id,
            device=device,
            hf_token=self.settings.HF_TOKEN,
        )

        try:
            import torch  # type: ignore[import-not-found]
        except ImportError as exc:
            raise TranscriptionError(
                "PyTorch is not installed. Install with: pip install torch (see backend/requirements-ai.txt)."
            ) from exc

        raw_segments: list[Segment] = []
        try:
            with torch.inference_mode():
                for start_sec, end_sec in chunks:
                    start_sample = max(0, int(round(start_sec * sample_rate)))
                    end_sample = min(len(audio), int(round(end_sec * sample_rate)))
                    chunk_audio = audio[start_sample:end_sample]
                    if len(chunk_audio) == 0:
                        continue
                    waveform = torch.from_numpy(np.ascontiguousarray(chunk_audio)).unsqueeze(0).to(device)
                    transcription = model(waveform, forced_lang, decoding)
                    if isinstance(transcription, (list, tuple)):
                        text_value = " ".join(str(item) for item in transcription if item is not None)
                    else:
                        text_value = str(transcription or "")
                    text_value = text_value.strip()
                    if not text_value:
                        continue
                    raw_segments.append(
                        Segment(
                            segment_id=len(raw_segments) + 1,
                            start=round(start_sec, 3),
                            end=round(end_sec, 3),
                            text=text_value,
                        )
                    )
        except TranscriptionError:
            raise
        except Exception as exc:
            raise TranscriptionError(
                f"IndicConformer inference failed ({decoding}): {exc}"
            ) from exc

        processed = postprocess_segments(raw_segments)
        duration_ms = round((time.perf_counter() - start_ts) * 1000, 2)
        self.last_metadata = {
            "provider": "indicconformer",
            "model": model_id,
            "device": device,
            "decoding": decoding,
            "num_chunks": len(chunks),
        }

        if project_id:
            transcript_dir = self.settings.get_storage_dir("transcripts", project_id, create=True)
            save_segments_json(
                processed,
                transcript_dir / "transcript.json",
                metadata={
                    "project_id": project_id,
                    "language": forced_lang,
                    "provider": "indicconformer",
                    "model": model_id,
                    "device": device,
                    "decoding": decoding,
                    "fallback_used": False,
                    "fallback_reason": None,
                },
            )

        log_extra: dict[str, Any] = {
            "model": model_id,
            "device": device,
            "decoding": decoding,
            "num_chunks": len(chunks),
            "audio_duration_sec": audio_duration_sec,
            "duration_ms": duration_ms,
        }
        if project_id:
            log_extra["project_id"] = project_id
            log_extra["step"] = "transcribing"

        logger.info(
            "IndicConformer transcription produced %d segments from %d VAD chunks",
            len(processed),
            len(chunks),
            extra=log_extra,
        )
        return processed

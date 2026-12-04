# Architecture Overview

This document defines the architectural rules, boundaries, and pipeline flow for the AI Video Dubbing Platform Proof of Concept (PoC).

## 1. System Design Goals

- **Config-driven language extensibility**: PoC supports Marathi (`mr`) as source and Hindi (`hi`) and English (`en`) as target languages. Adding new languages or swapping voices/models must be a configuration change rather than a pipeline rewrite.
- **Strict phase discipline**:
  - **Phase 1**: Single-speaker multilingual dubbing using standard (non-cloned) voices.
  - **Phase 2**: Speaker diarization, consent-based voice cloning, and multi-speaker dubbing.
  - **Phase 3**: Lip-sync and production hardening.
- **Hardware portability**: Windows 10/11 compatible; automatically detects CUDA (`device = "cuda" if available else "cpu"`) and selects appropriate `compute_type`, falling back to CPU gracefully.

---

## 2. Core Architecture Rules

1. **Swappable AI Interfaces (ABCs)**  
   Every AI capability sits behind an abstract base class and is selected via configuration:
   - Phase 1: `Transcriber`, `Translator`, `TTSProvider`
   - Phase 2 (future): `Diarizer`, `VoiceCloner`
   - Phase 3 (future): `LipSyncer`
2. **Idempotent, Artifact-Backed Steps**  
   Each step persists validated intermediate artifacts to disk (`transcript.json`, `translation_<lang>.json`, per-segment `.wav` files, `dubbed_audio_<lang>.wav`, and final output `.mp4`). On retry, if a step's artifact already exists and passes validation, that step is skipped.
3. **Independent Per-Language Jobs**  
   Each target language runs as an independent dubbing job with its own `status`, `progress`, and `error`. A failure in one target language must never delete or block another language's successful output. Project-level status resolves to `completed`, `partial`, or `failed`.
4. **Non-Blocking HTTP API**  
   Upload and job creation endpoints return immediately after persistence/validation. Heavy media and AI work executes asynchronously in the background while the frontend polls project/job status.
5. **Background Execution Abstraction**  
   PoC uses a single-worker in-process `ThreadPoolExecutor(max_workers=1)` behind a `JobRunner` interface (GPU-safe serialization). Celery/Redis can replace this runner later without modifying pipeline logic.
6. **Lazy Model Loading & Sequential GPU Memory**  
   Heavy AI models load lazily on first use, are cached in memory across jobs when appropriate, and avoid holding multiple large GPU models in VRAM simultaneously (unloading / clearing cache between stages if needed).
7. **Config-Driven Paths (`pathlib`)**  
   All filesystem paths derive from settings (`STORAGE_PATH`, etc.) using `pathlib.Path` with zero hardcoded absolute paths.
8. **Structured Logging**  
   JSON-formatted (or structured key-value) logs include `project_id`, `job_id`, `step`, `duration_ms`, and `model` name. Secrets (such as `HF_TOKEN`) are never logged.
9. **Media Validation & Security**  
   - Validate uploaded files with `ffprobe` (not file extensions alone).
   - Enforce `MAX_UPLOAD_SIZE_MB` and `MAX_VIDEO_DURATION_SEC`.
   - Sanitize filenames by storing files under generated UUID names on disk.
   - Restrict CORS to `CORS_ORIGINS`.
   - Serve downloadable outputs exclusively through project-scoped API endpoints.
10. **Error Hierarchy & Code Quality**  
    Clear domain exceptions (`MediaValidationError`, `TranscriptionError`, `TranslationError`, `TTSError`, `SyncError`, `MergeError`) map to clean user-facing API error messages.
11. **Dependency & Verification Discipline**  
    Core dependencies (`requirements.txt`) and AI dependencies (`requirements-ai.txt`) are separated and pinned only after verified installation on Python 3.11 / Windows. Unverified licenses, versions, or compatibility details are explicitly marked `TO VERIFY` in `docs/model-evaluation.md`.

---

## 3. Pipeline Flow & Status Lifecycle

### Exact Job Status Values

`uploaded` -> `queued` -> `extracting_audio` -> `transcribing` -> `translating` -> `generating_speech` -> `synchronizing_audio` -> `merging_video` -> `completed` | `failed`

### End-to-End Flow

```mermaid
flowchart TD
    U["Upload Video (POST /api/v1/upload)"] --> V["Validate via ffprobe & Save UUID MP4 (uploaded)"]
    V --> Q["Enqueue Per-Language Jobs via JobRunner (queued)"]

    subgraph Shared Project Prep
        Q --> EA["Extract Source Audio WAV (extracting_audio)"]
        EA --> VAD["Silero VAD Speech Chunking"]
        VAD --> IC["IndicConformer CTC/RNNT (primary)"]
        IC --> VAL{"validate_transcript()"}
        VAL -- valid --> TR["Write transcript.json + transcript_meta.json"]
        VAL -- invalid or error --> UNLOAD["Unload Primary Model Memory"]
        UNLOAD --> WH["faster-whisper (optional fallback)"]
        WH --> TR
    end

    TR --> J1["Target Job: Hindi (hi)"]
    TR --> J2["Target Job: English (en)"]

    subgraph Per-Language Pipeline
        J1 --> TL["Translate -> translation_hi.json (translating)"]
        TL --> TTS["Synthesize Segment WAVs (generating_speech)"]
        TTS --> SY["Time-Align Segments -> dubbed_audio_hi.wav (synchronizing_audio)"]
        SY --> MV["Merge Dubbed Audio + Video -> MP4 (merging_video)"]
        MV --> C["completed / failed"]
    end

    C --> PS["Aggregate Project Status: completed | partial | failed"]
```

### Storage Layout (`STORAGE_PATH`)

| Directory | Contents |
| --- | --- |
| `uploads/` | Sanitized UUID-named original uploaded `.mp4` files |
| `extracted_audio/` | Extracted source `.wav` audio tracks |
| `transcripts/` | Source `transcript.json` and `transcript_meta.json` (provider, model, fallback status) artifacts |
| `translations/` | Per-language `translation_<lang>.json` artifacts |
| `generated_audio/` | Per-segment synthesized `.wav` files and `dubbed_audio_<lang>.wav` |
| `outputs/` | Final dubbed `.mp4` files served via project-scoped endpoints |

---

## 4. Database & API Overview

- **Persistence**: SQLAlchemy 2.x with local SQLite (`DATABASE_URL=sqlite:///./storage/app.db`) by default; PostgreSQL supported via `DATABASE_URL`.
- **Core Entities**: `Project`, `DubbingJob` (one per target language), `OutputFile`.
- **API v1 Endpoints**:
  - `upload.py`: Video upload & validation (`POST`)
  - `projects.py`: Project listing, status polling, transcript/translation inspection, retries
  - `outputs.py`: Project-scoped dubbed video streaming / download
  - `languages.py`: Supported source/target language and voice configuration

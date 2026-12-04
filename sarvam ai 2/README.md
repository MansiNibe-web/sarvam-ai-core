# AI Video Dubbing Platform (PoC)

A modular Proof of Concept (PoC) studio for automated multilingual video dubbing. Upload a source video, choose target languages, monitor per-language pipeline progress, inspect transcripts/translations, preview side-by-side, and download dubbed MP4s.

## PoC Scope

- **Source language**: Marathi (`mr`)
- **Target languages**: Hindi (`hi`), English (`en`)
- **Extensibility**: Adding languages, voices, or AI providers is configuration-driven via abstract interfaces (`Transcriber`, `Translator`, `TTSProvider`).
- **Workflow**: Upload -> Choose languages -> Live progress -> Side-by-side preview -> Transcript review -> Download.

---

## Tech Stack

- **Backend**: Python 3.11, FastAPI, Uvicorn, SQLAlchemy 2.x, Pydantic v2, `pydantic-settings`
- **Database**: SQLite by default (`DATABASE_URL=sqlite:///./storage/app.db`); PostgreSQL supported via `DATABASE_URL`
- **Background Execution**: Single-worker `ThreadPoolExecutor(max_workers=1)` behind a `JobRunner` interface (swappable to Celery/Redis later)
- **Media Processing**: `ffmpeg` and `ffprobe` (via subprocess list args), `librosa` / `soundfile`
- **AI Backends (pluggable)**: `faster-whisper`, `IndicTrans2` (+ `IndicTransToolkit`), pluggable TTS (`edge-tts`, `XTTS`, `Indic Parler-TTS`)
- **Frontend**: Node.js LTS, React 18 + Vite (JavaScript)
- **Testing**: `pytest` + `httpx` `TestClient`

---

## Phase Roadmap

| Phase | Scope | Status |
| --- | --- | --- |
| **Phase 0** | Repository skeleton, environment configuration, architecture & evaluation docs | Current |
| **Phase 1** | End-to-end multilingual dubbing (`mr` -> `hi`, `en`) using standard (non-cloned) voices | Planned |
| **Phase 2** | Speaker diarization + consent-based voice cloning + multi-speaker dubbing | Planned |
| **Phase 3** | Lip-sync integration + production hardening (distributed workers, scaling, observability) | Planned |

---

## Repository Structure

```text
backend/
  app/
    api/v1/          # Upload, projects, outputs, languages endpoints
    core/            # Config, database, structured logging, error classes
    models/          # SQLAlchemy ORM models (Project, DubbingJob, OutputFile)
    schemas/         # Pydantic v2 request/response schemas
    services/        # Audio/video/sync services, dubbing pipeline, AI interfaces & impls
    workers/         # JobRunner abstraction and single-worker executor
    utils/           # File, media, and text utilities
  storage/           # Gitignored runtime artifacts (uploads, audio, transcripts, translations, outputs)
  tests/             # Pytest suite
  scripts/           # Standalone per-model verification scripts
  .env.example       # Environment variable template
frontend/            # React 18 + Vite studio UI
docs/                # Architecture, setup, model evaluation, and testing docs
scripts/             # Windows PowerShell helper scripts
```

---

## Quick Environment Check (Windows PowerShell)

Run the environment check script from the repository root to verify Python, Node.js, FFmpeg/ffprobe, GPU/CUDA, disk space, and RAM:

```powershell
.\scripts\check_env.ps1
```

See [docs/architecture.md](docs/architecture.md) for pipeline and architecture rules, and [docs/model-evaluation.md](docs/model-evaluation.md) for model licensing and verification status.

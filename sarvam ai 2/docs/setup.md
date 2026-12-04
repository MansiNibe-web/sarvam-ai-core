# Local Setup Guide (Windows 10/11)

This guide covers setting up and running the Phase 1 backend and AI dubbing pipeline on Windows using PowerShell.

## Prerequisites

- **Python 3.11** (verify with `python --version`)
- **FFmpeg & ffprobe** available on `PATH` (verify with `ffmpeg -version` and `ffprobe -version`)
- **Node.js LTS** (needed for the frontend)
- *(Optional)* **NVIDIA GPU + recent CUDA driver** for fast Whisper / IndicTrans2 / Indic Parler-TTS inference (`nvidia-smi`)

Run the repository environment check first:

```powershell
.\scripts\check_env.ps1
```

---

## Backend Core Setup

1. **Create and activate the Python virtual environment** at `backend\venv`:

```powershell
python -m venv backend\venv
.\backend\venv\Scripts\Activate.ps1
```

2. **Install core backend dependencies**:

```powershell
pip install --upgrade pip
pip install -r backend\requirements.txt
```

3. **Configure environment variables**:

```powershell
Copy-Item backend\.env.example backend\.env
```

Review `backend\.env` and adjust `FFMPEG_PATH`, `FFPROBE_PATH`, `CORS_ORIGINS`, `DEVICE`, `TRANSCRIPTION_PRIMARY`, `TRANSCRIPTION_FALLBACK`, `TTS_PROVIDER`, or `DATABASE_URL` if needed.

New transcription configuration keys (all optional; backward-compatible defaults apply if omitted from an existing `.env`):
- `TRANSCRIPTION_PRIMARY=indicconformer` (`indicconformer` | `whisper`)
- `TRANSCRIPTION_FALLBACK=whisper` (`whisper` | `none`)
- `ENABLE_TRANSCRIPTION_FALLBACK=true`
- `INDICCONFORMER_MODEL_ID=ai4bharat/indic-conformer-600m-multilingual`
- `INDICCONFORMER_DECODING=ctc` (`ctc` | `rnnt`)
- `INDICCONFORMER_MAX_CHUNK_SEC=20`
- `FORCE_RETRANSCRIBE=false`

---

## AI Dependencies Setup (`requirements-ai.txt`)

AI packages are separated from `requirements.txt` so core API development and tests stay lightweight.

1. **Install PyTorch and torchaudio FIRST** (choose either CPU or CUDA; do not mix index URLs):

```powershell
# Option A: CPU-only
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu

# Option B: NVIDIA CUDA 12.1 (check `nvidia-smi` for driver CUDA support)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
```

2. **Install Phase 1 AI dependencies**:

```powershell
pip install -r backend\requirements-ai.txt
```

3. *(Optional)* **Install alternative TTS providers**:
   - **Indic Parler-TTS** (NVIDIA GPU recommended):
     ```powershell
     pip install git+https://github.com/huggingface/parler-tts.git
     ```
   - **Coqui XTTS-v2** *(NON-COMMERCIAL CPML weights license — verify before any commercial use)*:
     ```powershell
     pip install coqui-tts
     ```

### Known Windows / Python 3.11 Notes & Conflicts

- **`IndicTransToolkit` on Windows**: Upstream `IndicTransToolkit` primarily targets Linux/WSL2 and may require **Microsoft Visual C++ Build Tools** when building from source on native Windows (`pip install git+https://github.com/VarunGumma/IndicTransToolkit.git`), or running inside **WSL2**.
- **`numpy` / `transformers` alignment**: Core `requirements.txt` uses `numpy==2.4.6` + `librosa==0.11.0`. If optional `coqui-tts` requests an older `numpy` or `transformers` range, verify compatibility in a separate venv before upgrading/downgrading.
- **Unverified in sandbox**: Exact PyPI resolution of `requirements-ai.txt` against CUDA wheels was not executed in an offline sandbox; verify in your target Python 3.11 environment after installing `torch`.

---

## First-Run Model Downloads & `HF_TOKEN`

Models are downloaded lazily on first run and cached under `%USERPROFILE%\.cache\huggingface\hub` (configurable via `HF_HOME`).

| Component | Model / Repo ID | Approx. Download Size (TO VERIFY) | Notes |
| --- | --- | --- | --- |
| IndicConformer STT *(primary)* | `ai4bharat/indic-conformer-600m-multilingual` | TO VERIFY | Requires `trust_remote_code=True`; cached under `%USERPROFILE%\.cache\huggingface\hub`; uses Silero VAD via `faster-whisper` for chunking |
| Whisper STT *(fallback / optional primary)* | `Systran/faster-whisper-large-v3-turbo` (`large-v3-turbo`) / `small` | ~500 MB - 1.6 GB (TO VERIFY) | Downloaded automatically by `faster-whisper` |
| IndicTrans2 (`mr -> en`) | `ai4bharat/indictrans2-indic-en-dist-200M` | ~1.3 GB (TO VERIFY) | Requires `trust_remote_code=True` |
| IndicTrans2 (`mr -> hi`) | `ai4bharat/indictrans2-indic-indic-dist-200M` | ~1.3 GB (TO VERIFY) | Requires `trust_remote_code=True` |
| Edge TTS (`edge_tts`) | Remote neural voices | 0 MB local weights | Requires internet access |
| Indic Parler-TTS *(optional)* | `ai4bharat/indic-parler-tts` | ~3.5 GB (TO VERIFY) | GPU strongly recommended |
| Coqui XTTS-v2 *(optional)* | `tts_models/multilingual/multi-dataset/xtts_v2` | ~1.8 GB (TO VERIFY) | Cached under `%LOCALAPPDATA%\tts`; CPML non-commercial |

### `HF_TOKEN` Setup

If a Hugging Face repository is gated or you hit anonymous download rate limits:

1. Accept the model's license/terms on Hugging Face in your browser.
2. Create a read-only access token at <https://huggingface.co/settings/tokens>.
3. Set `HF_TOKEN=hf_...` in `backend\.env` (never commit `backend\.env` or log tokens).

---

## Standalone Model Verification & CLI Pipeline

From the `backend\` directory (with `backend\venv` activated):

```powershell
cd backend

# 1. Test IndicConformer transcription (Marathi primary)
python scripts\test_indicconformer.py path\to\sample_30s.mp4 --lang mr

# 1b. Test Whisper transcription (Marathi fallback)
python scripts\test_whisper.py path\to\sample_30s.mp4 --lang mr

# 1c. Compare IndicConformer vs Whisper side by side
python scripts\compare_transcribers.py path\to\sample_30s.mp4 --lang mr

# 2. Test IndicTrans2 translation (Hindi and English)
python scripts\test_translation.py "नमस्कार, आज आपण नवीन तंत्रज्ञान शिकणार आहोत." --target hi
python scripts\test_translation.py "नमस्कार, आज आपण नवीन तंत्रज्ञान शिकणार आहोत." --target en

# 3. Test TTS synthesis
python scripts\test_tts.py "नमस्ते, यह एक परीक्षण है।" --lang hi --out out_hi.wav
python scripts\test_tts.py "Hello, this is a test." --lang en --out out_en.wav

# 4. Run full end-to-end CLI pipeline
python scripts\run_pipeline_cli.py path\to\sample_30s.mp4 --targets hi en
```

---

## Run the Backend Server

From the `backend\` directory (with `backend\venv` activated):

```powershell
cd backend
uvicorn app.main:app --reload --port 8000
```

Or from the repository root:

```powershell
.\scripts\run_backend.ps1
```

Once running:
- Health check: `http://127.0.0.1:8000/health`
- Interactive Swagger docs: `http://127.0.0.1:8000/docs`

---

## Run Tests

From the `backend\` directory (with `backend\venv` activated):

```powershell
cd backend
pytest
```

---

## Troubleshooting

- **CUDA not found (`device="cpu"` despite having an NVIDIA GPU)**:
  1. Run `nvidia-smi` to confirm the NVIDIA driver is installed.
  2. Verify PyTorch was installed with a CUDA wheel (`python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"`). If `torch.version.cuda` is `None`, you installed the CPU wheel — reinstall `torch` + `torchaudio` with the `--index-url https://download.pytorch.org/whl/cu121` (or matching CUDA) URL.
  3. For `faster-whisper` CUDA errors mentioning `cublas64_12.dll` / `cudnn`, ensure CUDA 12 runtime libraries are available or set `DEVICE=cpu` in `backend\.env` as a fallback.

- **Out of Memory (OOM) on GPU or RAM**:
  1. Set `WHISPER_MODEL_SIZE=base` or `tiny` in `backend\.env`.
  2. Set `TRANSLATION_DEVICE=cpu` to keep GPU VRAM free while running Whisper on GPU, or set `DEVICE=cpu`.
  3. The pipeline automatically clears unused IndicTrans2 models via `torch.cuda.empty_cache()` when switching directions, and processes targets sequentially.

- **`ffmpeg` or `ffprobe` not found on `PATH`**:
  1. Install FFmpeg on Windows: `winget install Gyan.FFmpeg` (then open a new terminal).
  2. Alternatively, set full paths in `backend\.env`:
     ```env
     FFMPEG_PATH=C:\path\to\ffmpeg.exe
     FFPROBE_PATH=C:\path\to\ffprobe.exe
     ```

- **Model download failures / timeouts / HTTP 401/403**:
  1. Check internet connectivity and disk space (`>= 10 GB` free recommended).
  2. For gated Hugging Face repositories or rate limits, set `HF_TOKEN` in `backend\.env`.
  3. On unstable connections, retry; Hugging Face `hub` resumes partially downloaded files automatically.

- **IndicTrans2 `trust_remote_code` or `IndicTransToolkit` errors**:
  1. `IndicTrans2Translator` passes `trust_remote_code=True` automatically when loading `ai4bharat/indictrans2-*`. If blocked by `HF_HUB_OFFLINE` or custom security settings, ensure local cached files exist and `trust_remote_code` is allowed.
  2. If `ImportError: No module named 'IndicTransToolkit'` occurs on Windows, install Microsoft Visual C++ Build Tools and run `pip install git+https://github.com/VarunGumma/IndicTransToolkit.git`, or run inside WSL2.
  3. Ensure `transformers` version matches `IndicTransToolkit` requirements (`transformers>=4.46.0`; check upstream `IndicTransToolkit` README if tokenizer API errors appear).

# Model & Provider Evaluation

This document tracks speech-to-text, machine translation, text-to-speech, and future-phase models considered for the AI Video Dubbing Platform.

> [!IMPORTANT]
> Per architecture rule 11, any license, version compatibility, API availability, or hardware/language detail that has not been directly verified in this environment is explicitly marked **`TO VERIFY`** rather than guessed.

## Candidate Models & Providers

| Model | Repo | Version | Languages | Hardware | License of Code | License of Weights | Commercial Use | Limitations | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| IndicConformer (`600M`) | `ai4bharat/indic-conformer-600m-multilingual` | `transformers==4.40.2` (verified in `test_indicconformer.py`; `trust_remote_code=True`) | Marathi (`mr`) + Indic multilingual (TO VERIFY) | CPU or NVIDIA CUDA GPU (TO VERIFY) | TO VERIFY | TO VERIFY | TO VERIFY | No native timestamps; segment times come from Silero VAD chunking (`faster_whisper.vad`); `trust_remote_code=True` required; potential `transformers` version tension with IndicTrans2 (`>=4.46.0`) | Active (Phase 1 primary STT) |
| faster-whisper (`small` / `large-v3-turbo`) | `SYSTRAN/faster-whisper` (`Systran/faster-whisper-small`) | `>=1.1.0` (TO VERIFY exact pin) | Multilingual (`mr` forced in PoC) | CPU (`int8`) or NVIDIA CUDA (`float16`) | TO VERIFY | TO VERIFY (OpenAI Whisper weights) | TO VERIFY | Marathi transcription accuracy and punctuation quality on noisy/conversational audio — TO VERIFY | Active (Phase 1 STT fallback / optional primary) |
| IndicTrans2 (`mr -> en`) | `ai4bharat/indictrans2-indic-en-dist-200M` (+ `VarunGumma/IndicTransToolkit`) | `transformers>=4.46.0` (TO VERIFY) | `mar_Deva` -> `eng_Latn` | CPU (`float32`) or NVIDIA CUDA (`float16`) | TO VERIFY | TO VERIFY | TO VERIFY | Requires `trust_remote_code=True` and `IndicTransToolkit`; native Windows build of `IndicTransToolkit` TO VERIFY | Active (Phase 1 primary `en` MT) |
| IndicTrans2 (`mr -> hi`) | `ai4bharat/indictrans2-indic-indic-dist-320M` (+ `VarunGumma/IndicTransToolkit`) | `transformers>=4.46.0` (TO VERIFY) | `mar_Deva` -> `hin_Deva` | CPU (`float32`) or NVIDIA CUDA (`float16`) | TO VERIFY | TO VERIFY | TO VERIFY | Requires `trust_remote_code=True` and `IndicTransToolkit`; `HF_TOKEN` gating TO VERIFY | Active (Phase 1 primary `hi` MT) |
| LLM Translator Stub | N/A (interface stub `LLMTranslatorStub`) | N/A | Configurable | API / remote | Project code | N/A | Depends on chosen API | Disabled by default; placeholder showing `Translator` ABC swappability | Stub (Optional / Disabled) |
| edge-tts | `rany2/edge-tts` | `>=7.0.0` (TO VERIFY exact pin) | `hi` (`hi-IN-SwaraNeural`), `en` (`en-US-AriaNeural`) | Network-based (no GPU required) | TO VERIFY | N/A (remote service) | TO VERIFY (service ToS & rate limits) | Requires internet access; unofficial service wrapper; outputs MP3 normalized via ffmpeg to 24 kHz mono WAV | Active (Phase 1 default TTS) |
| Indic Parler-TTS | `ai4bharat/indic-parler-tts` (`huggingface/parler-tts`) | TO VERIFY | `hi`, `en` (+ Indic languages — TO VERIFY) | NVIDIA CUDA GPU strongly recommended (CPU very slow) | TO VERIFY | TO VERIFY | TO VERIFY | Slow on CPU; exact Windows/PyTorch version compatibility & prompt prosody consistency TO VERIFY | Implemented (Phase 1 optional TTS) |
| XTTS-v2 (`coqui-tts`) | `idiap/coqui-ai-TTS` (`tts_models/multilingual/multi-dataset/xtts_v2`) | `>=0.24.0` (TO VERIFY) | `hi`, `en` (built-in speaker in Phase 1) | NVIDIA CUDA GPU recommended (CPU slow) | TO VERIFY (MPL-2.0 — TO VERIFY) | **CPML (Non-Commercial — TO VERIFY)** | **NO — Non-Commercial (CPML) — TO VERIFY** | Non-commercial weights restriction; Python 3.11 / `numpy` / `transformers` version conflicts TO VERIFY | Implemented (Phase 1 optional, non-commercial warning) |
| Speaker Diarization (e.g., pyannote.audio) | TO VERIFY | TO VERIFY | Language-agnostic audio diarization | CPU or CUDA GPU — TO VERIFY | TO VERIFY | TO VERIFY | TO VERIFY | Phase 2 only; gated HF weights & overlap handling TO VERIFY | Deferred (Phase 2) |
| Lip-Sync (e.g., Wav2Lip / MuseTalk / LatentSync) | TO VERIFY | TO VERIFY | Language-agnostic visual lip-sync | CUDA GPU required — TO VERIFY | TO VERIFY | TO VERIFY | TO VERIFY | Phase 3 only; resolution artifacts & restrictive weights licenses TO VERIFY | Deferred (Phase 3) |

---

## Verification Checklist (Before Production / Commercial Use)

- [ ] Verify exact PyPI / GitHub package versions of `backend/requirements-ai.txt` on target Python 3.11 / Windows 10/11 hardware.
- [ ] Verify CPU vs CUDA PyTorch wheels and `ctranslate2` / `faster-whisper` runtime libraries.
- [ ] Verify `IndicTrans2` + `IndicTransToolkit` installation on native Windows vs WSL2.
- [ ] Verify upstream `LICENSE` files and Hugging Face model cards for both **code** and **weights** before any commercial deployment (especially `XTTS-v2` CPML and `edge-tts` ToS).
- [ ] Benchmark Marathi (`mr`) ASR word error rate, `mr -> hi` / `mr -> en` translation quality, and TTS naturalness on a 30-second Marathi test clip.

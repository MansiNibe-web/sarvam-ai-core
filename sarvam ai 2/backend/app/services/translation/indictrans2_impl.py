from __future__ import annotations

import gc
import threading
import time
from dataclasses import dataclass
from typing import Any

from app.core.config import Settings, get_settings
from app.core.errors import TranslationError, UnsupportedLanguageError
from app.core.logging import get_logger
from app.services.transcription.base import Segment, save_segments_json
from app.services.translation.base import Translator

logger = get_logger(__name__)

FLORES_TAGS: dict[str, str] = {
    "mr": "mar_Deva",
    "hi": "hin_Deva",
    "en": "eng_Latn",
}

INDICTRANS2_MODELS: dict[tuple[str, str], str] = {
    ("mr", "en"): "ai4bharat/indictrans2-indic-en-dist-200M",
    ("mr", "hi"): "ai4bharat/indictrans2-indic-indic-dist-320M",
}


@dataclass
class _LoadedDirectionModel:
    model_id: str
    device: str
    tokenizer: Any
    model: Any
    processor: Any


_DIRECTION_CACHE: dict[str, _LoadedDirectionModel] = {}
_CACHE_LOCK = threading.Lock()
_USED_DIRECTIONS: set[str] = set()


def clear_translation_cache(exclude_model_id: str | None = None) -> None:
    """Release cached translation models and reclaim CUDA memory."""
    with _CACHE_LOCK:
        keys_to_remove = [k for k in _DIRECTION_CACHE if k != exclude_model_id]
        for key in keys_to_remove:
            _DIRECTION_CACHE.pop(key, None)

    gc.collect()
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _resolve_translation_device(settings: Settings) -> str:
    configured = settings.TRANSLATION_DEVICE.strip().lower()
    if configured in {"cuda", "cpu"}:
        return configured
    return settings.resolve_device()


def _get_direction_model(model_id: str, device: str, hf_token: str | None) -> _LoadedDirectionModel:
    """Lazy-load and cache an IndicTrans2 model/tokenizer/IndicProcessor per model direction."""
    with _CACHE_LOCK:
        cached = _DIRECTION_CACHE.get(model_id)
        if cached is not None and cached.device == device:
            return cached

        # Avoid keeping multiple large translation models on GPU VRAM simultaneously.
        if device == "cuda" and _DIRECTION_CACHE:
            for existing_id in list(_DIRECTION_CACHE.keys()):
                if existing_id != model_id:
                    _DIRECTION_CACHE.pop(existing_id, None)
            gc.collect()
            try:
                import torch  # type: ignore[import-not-found]

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

        try:
            import torch  # type: ignore[import-not-found]
            from IndicTransToolkit import IndicProcessor  # type: ignore[import-not-found]
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer  # type: ignore[import-not-found]
        except ImportError as exc:
            raise TranslationError(
                "IndicTrans2 dependencies (torch, transformers, sentencepiece, IndicTransToolkit) "
                "are not installed. See backend/requirements-ai.txt and docs/setup.md."
            ) from exc

        token = hf_token.strip() if hf_token and hf_token.strip() else None
        dtype = torch.float16 if device == "cuda" else torch.float32

        try:
            logger.info(
                "Loading IndicTrans2 model '%s' (device=%s)",
                model_id,
                device,
                extra={"model": model_id},
            )
            tokenizer = AutoTokenizer.from_pretrained(
                model_id,
                trust_remote_code=True,
                token=token,
            )
            model = AutoModelForSeq2SeqLM.from_pretrained(
                model_id,
                trust_remote_code=True,
                torch_dtype=dtype,
                token=token,
            ).to(device)
            model.eval()
            processor = IndicProcessor(inference=True)
        except Exception as exc:
            raise TranslationError(f"Failed to load IndicTrans2 model '{model_id}': {exc}") from exc

        loaded = _LoadedDirectionModel(
            model_id=model_id,
            device=device,
            tokenizer=tokenizer,
            model=model,
            processor=processor,
        )
        _DIRECTION_CACHE[model_id] = loaded
        _USED_DIRECTIONS.add(model_id)
        return loaded


class IndicTrans2Translator(Translator):
    """Segment translator backed by AI4Bharat IndicTrans2 distilled models."""

    def __init__(
        self,
        settings: Settings | None = None,
        batch_size: int = 8,
        num_beams: int = 5,
        max_length: int = 512,
    ) -> None:
        self.settings = settings or get_settings()
        self.batch_size = max(1, int(batch_size))
        self.num_beams = max(1, int(num_beams))
        self.max_length = max(64, int(max_length))

    def _translate_texts(
        self,
        bundle: _LoadedDirectionModel,
        texts: list[str],
        src_tag: str,
        tgt_tag: str,
    ) -> list[str]:
        import torch  # type: ignore[import-not-found]

        preprocessed = bundle.processor.preprocess_batch(
            texts,
            src_lang=src_tag,
            tgt_lang=tgt_tag,
        )
        inputs = bundle.tokenizer(
            preprocessed,
            truncation=True,
            max_length=self.max_length,
            padding="longest",
            return_tensors="pt",
            return_attention_mask=True,
        ).to(bundle.device)

        with torch.no_grad():
            generated = bundle.model.generate(
                **inputs,
                use_cache=True,
                min_length=0,
                max_length=self.max_length,
                num_beams=self.num_beams,
                num_return_sequences=1,
            )

        with bundle.tokenizer.as_target_tokenizer():
            decoded = bundle.tokenizer.batch_decode(
                generated.detach().cpu().tolist(),
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True,
            )

        return list(bundle.processor.postprocess_batch(decoded, lang=tgt_tag))

    def _translate_single_with_retry(
        self,
        bundle: _LoadedDirectionModel,
        seg: Segment,
        src_tag: str,
        tgt_tag: str,
    ) -> Segment:
        last_error: Exception | None = None
        for _attempt in range(2):
            try:
                results = self._translate_texts(bundle, [seg.text], src_tag, tgt_tag)
                candidate = (results[0] if results else "").strip()
                if candidate:
                    return Segment(
                        segment_id=seg.segment_id,
                        start=seg.start,
                        end=seg.end,
                        text=candidate,
                        warning=seg.warning,
                    )
            except Exception as exc:
                last_error = exc

        logger.warning(
            "Translation failed for segment %d; falling back to source text: %s",
            seg.segment_id,
            last_error,
            extra={"model": bundle.model_id},
        )
        return Segment(
            segment_id=seg.segment_id,
            start=seg.start,
            end=seg.end,
            text=seg.text,
            warning=f"Translation failed; fell back to source text ({last_error or 'empty output'}).",
        )

    def translate(
        self,
        segments: list[Segment],
        src_lang: str,
        tgt_lang: str,
        project_id: str | None = None,
    ) -> list[Segment]:
        """Translate ordered segments from src_lang to tgt_lang using IndicTrans2."""
        src = src_lang.strip().lower()
        tgt = tgt_lang.strip().lower()
        if src not in FLORES_TAGS or tgt not in FLORES_TAGS:
            raise UnsupportedLanguageError(f"Unsupported translation pair: {src_lang} -> {tgt_lang}")

        model_id = INDICTRANS2_MODELS.get((src, tgt))
        if model_id is None:
            raise UnsupportedLanguageError(f"No IndicTrans2 model configured for {src} -> {tgt}.")

        src_tag = FLORES_TAGS[src]
        tgt_tag = FLORES_TAGS[tgt]
        device = _resolve_translation_device(self.settings)

        start_ts = time.perf_counter()
        if not segments:
            translated_segments: list[Segment] = []
        else:
            bundle = _get_direction_model(
                model_id=model_id,
                device=device,
                hf_token=self.settings.HF_TOKEN,
            )
            translated_segments = []
            for start_idx in range(0, len(segments), self.batch_size):
                chunk = segments[start_idx : start_idx + self.batch_size]
                chunk_texts = [seg.text for seg in chunk]
                try:
                    outputs = self._translate_texts(bundle, chunk_texts, src_tag, tgt_tag)
                    if len(outputs) != len(chunk):
                        raise TranslationError("Mismatched translation batch output count.")
                    for seg, translated_text in zip(chunk, outputs):
                        cleaned = (translated_text or "").strip()
                        if cleaned:
                            translated_segments.append(
                                Segment(
                                    segment_id=seg.segment_id,
                                    start=seg.start,
                                    end=seg.end,
                                    text=cleaned,
                                    warning=seg.warning,
                                )
                            )
                        else:
                            translated_segments.append(
                                self._translate_single_with_retry(bundle, seg, src_tag, tgt_tag)
                            )
                except Exception as exc:
                    logger.warning(
                        "Batch translation failed (%s); retrying %d segments individually",
                        exc,
                        len(chunk),
                        extra={"model": model_id},
                    )
                    for seg in chunk:
                        translated_segments.append(
                            self._translate_single_with_retry(bundle, seg, src_tag, tgt_tag)
                        )

            # Free GPU cache when multiple directions have been loaded in the same process.
            if device == "cuda" and len(_USED_DIRECTIONS) > 1:
                clear_translation_cache(exclude_model_id=model_id)

        duration_ms = round((time.perf_counter() - start_ts) * 1000, 2)
        if project_id:
            trans_dir = self.settings.get_storage_dir("translations", project_id, create=True)
            save_segments_json(
                translated_segments,
                trans_dir / f"translation_{tgt}.json",
                metadata={
                    "project_id": project_id,
                    "source_language": src,
                    "target_language": tgt,
                    "src_tag": src_tag,
                    "tgt_tag": tgt_tag,
                    "model": model_id,
                    "device": device,
                },
            )

        logger.info(
            "Translated %d segments (%s -> %s)",
            len(translated_segments),
            src,
            tgt,
            extra={"duration_ms": duration_ms, "model": model_id},
        )
        return translated_segments

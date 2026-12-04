"""Standalone test script for AI4Bharat IndicTrans2 translation.

Usage:
    python backend/scripts/test_translation.py "नमस्कार, आज आपण नवीन तंत्रज्ञान शिकणार आहोत." --target hi
    python backend/scripts/test_translation.py "नमस्कार, आज आपण नवीन तंत्रज्ञान शिकणार आहोत." --target en
"""

from __future__ import annotations

import argparse
import os
import sys
import time

MODEL_BY_TARGET = {
    "en": ("ai4bharat/indictrans2-indic-en-dist-200M", "eng_Latn"),
    "hi": ("ai4bharat/indictrans2-indic-indic-dist-320M", "hin_Deva"),
}
SRC_LANG_TAG = "mar_Deva"


def main() -> int:
    parser = argparse.ArgumentParser(description="Standalone IndicTrans2 translation test.")
    parser.add_argument("text", help="Marathi source text to translate.")
    parser.add_argument("--target", required=True, choices=["hi", "en"], help="Target language: hi or en.")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="Compute device.")
    args = parser.parse_args()

    missing: list[str] = []
    for mod in ("torch", "transformers", "sentencepiece", "IndicTransToolkit"):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)

    if missing:
        print(
            f"[ERROR] Missing dependencies: {', '.join(missing)}\n"
            "Install hints:\n"
            "  pip install transformers sentencepiece accelerate\n"
            "  pip install IndicTransToolkit\n"
            "  # Note for Windows: if IndicTransToolkit fails to build, ensure Microsoft C++ Build Tools\n"
            "  # are installed or install from source: git+https://github.com/VarunGumma/IndicTransToolkit.git",
            file=sys.stderr,
        )
        return 1

    import torch  # type: ignore[import-not-found]
    from IndicTransToolkit import IndicProcessor  # type: ignore[import-not-found]
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer  # type: ignore[import-not-found]

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    model_id, tgt_tag = MODEL_BY_TARGET[args.target]
    hf_token = os.getenv("HF_TOKEN") or None

    print(f"Loading model='{model_id}' on device='{device}' ({SRC_LANG_TAG} -> {tgt_tag})...")
    start_time = time.perf_counter()

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            trust_remote_code=True,
            token=hf_token,
        )
        dtype = torch.float16 if device == "cuda" else torch.float32
        model = AutoModelForSeq2SeqLM.from_pretrained(
            model_id,
            trust_remote_code=True,
            torch_dtype=dtype,
            token=hf_token,
        ).to(device)
        model.eval()
    except Exception as exc:
        print(
            f"[ERROR] Failed to load IndicTrans2 model '{model_id}': {exc}\n"
            "Hints:\n"
            "  - If the repo is gated or rate-limited, set HF_TOKEN in your environment or backend/.env.\n"
            "  - Ensure trust_remote_code=True is permitted and transformers/IndicTransToolkit versions match.",
            file=sys.stderr,
        )
        return 1

    ip = IndicProcessor(inference=True)
    batch = ip.preprocess_batch([args.text], src_lang=SRC_LANG_TAG, tgt_lang=tgt_tag)
    inputs = tokenizer(
        batch,
        truncation=True,
        padding="longest",
        return_tensors="pt",
        return_attention_mask=True,
    ).to(device)

    with torch.no_grad():
        generated = model.generate(
            **inputs,
            use_cache=True,
            min_length=0,
            max_length=256,
            num_beams=5,
            num_return_sequences=1,
        )

    with tokenizer.as_target_tokenizer():
        decoded = tokenizer.batch_decode(
            generated.detach().cpu().tolist(),
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )
    translated = ip.postprocess_batch(decoded, lang=tgt_tag)[0]
    elapsed = time.perf_counter() - start_time

    print("-" * 60)
    print(f"Source ({SRC_LANG_TAG}): {args.text}")
    print(f"Target ({tgt_tag})   : {translated}")
    print(f"Device               : {device}")
    print(f"Elapsed              : {elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

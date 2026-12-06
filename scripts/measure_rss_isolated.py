"""Measure peak RSS for a single model in an isolated subprocess.

Each model is loaded in a fresh subprocess so the numbers are not contaminated
by other models loaded in the same process.

Usage:
    python scripts/measure_rss_isolated.py [--model-dir PATH] [--mode short|long]
                                            [--chunk-batch N] [--model-name STR]

This script can be called directly for one model, or called by run_rss_all.py
to fan out across all candidates.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def measure(model_dir_path: str, mode: str, chunk_batch: int, model_name: str) -> None:
    try:
        import psutil
    except ImportError:
        print("psutil not installed; run: pip install psutil", file=sys.stderr)
        sys.exit(1)

    import onnxruntime as ort
    from tokenizers import Tokenizer

    mdir = Path(model_dir_path)

    # Determine which ONNX file to use
    for candidate in ("model_quantized.onnx", "model.onnx"):
        model_path = mdir / candidate
        if model_path.exists():
            break
    else:
        print(f"No ONNX model found in {mdir}", file=sys.stderr)
        sys.exit(1)

    tokenizer_path = mdir / "tokenizer.json"
    if not tokenizer_path.exists():
        # Try default cache
        from platformdirs import user_cache_dir
        default_mdir = Path(user_cache_dir("haloguard")) / "models" / "nli-deberta-v3-small"
        tokenizer_path = default_mdir / "tokenizer.json"

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.enable_truncation(max_length=512)

    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])

    proc = psutil.Process(os.getpid())
    rss_before = proc.memory_info().rss / 1e6

    import numpy as np

    if mode == "short":
        context = "The capital of France is Paris, a city known for the Eiffel Tower."
        response = "Paris is the capital of France."
        # Single inference
        enc = tokenizer.encode(context, response)
        input_ids = np.array([enc.ids], dtype=np.int64)
        attn_mask = np.array([enc.attention_mask], dtype=np.int64)
        for _ in range(5):  # small warmup
            sess.run(None, {"input_ids": input_ids, "attention_mask": attn_mask})

    elif mode == "long":
        # Simulate a chunked long-context call
        CHUNK_BATCH = chunk_batch
        base = "The quick brown fox jumps over the lazy dog. " * 30
        response = "According to the passage, the fox jumped over the dog."
        context = base * 3  # ~1000+ tokens worth

        # Simulate chunking logic: produce ~20 chunks
        sentences = [base[i * 60:(i + 1) * 60].strip() for i in range(30) if base[i * 60:(i + 1) * 60].strip()]
        window, step = 3, 2
        chunks = []
        for start in range(0, len(sentences) - window + 1, step):
            chunk = " ".join(sentences[start:start + window])
            chunks.append(chunk)

        # Batch inference with chunk_batch cap
        for batch_start in range(0, len(chunks), CHUNK_BATCH):
            batch = chunks[batch_start:batch_start + CHUNK_BATCH]
            for chunk in batch:
                enc = tokenizer.encode(chunk, response)
                input_ids = np.array([enc.ids], dtype=np.int64)
                attn_mask = np.array([enc.attention_mask], dtype=np.int64)
                sess.run(None, {"input_ids": input_ids, "attention_mask": attn_mask})

    rss_after = proc.memory_info().rss / 1e6
    peak_rss = proc.memory_full_info().uss / 1e6 if hasattr(proc.memory_full_info(), "uss") else rss_after

    size_mb = model_path.stat().st_size / 1e6
    print(
        f"MODEL={model_name}  MODE={mode}  CHUNK_BATCH={chunk_batch}  "
        f"SIZE_MB={size_mb:.1f}  RSS_BEFORE={rss_before:.1f}  RSS_AFTER={rss_after:.1f}  "
        f"PEAK_RSS={peak_rss:.1f}  PATH={model_path}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, help="directory with ONNX model")
    parser.add_argument("--mode", choices=["short", "long"], default="short")
    parser.add_argument("--chunk-batch", type=int, default=8, help="MAX_CHUNK_BATCH size")
    parser.add_argument("--model-name", default="unknown", help="label for output")
    args = parser.parse_args()

    measure(args.model_dir, args.mode, args.chunk_batch, args.model_name)


if __name__ == "__main__":
    main()

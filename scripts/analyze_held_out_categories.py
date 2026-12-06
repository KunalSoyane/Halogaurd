"""Evaluate held-out pairs per category across model candidates.

Identifies dominant failure classes and explains why MatMul-only/QDQ have low recall.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

CACHE = Path("C:/Users/Kunal/AppData/Local/haloguard/haloguard/Cache/models/nli-deberta-v3-small")
HELD_OUT = Path("tests/golden_dataset/held_out_pairs.jsonl")

MODELS = {
    "FP32-ORT": CACHE / "model.onnx",
    "Shipped-INT8": CACHE / "model_quantized.onnx",
    "Gather-INT8": CACHE / "model_gather_int8.onnx",
    "MatMul-Only": CACHE / "model_matmul_only.onnx",
    "Static-QDQ": CACHE / "model_qdq_per_channel.onnx",
}

def main():
    tokenizer = Tokenizer.from_file(str(CACHE / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=512)

    pairs = [json.loads(l) for l in HELD_OUT.read_text(encoding="utf-8").splitlines() if l.strip()]

    print(f"Total held-out pairs: {len(pairs)}")
    hallucinations = [p for p in pairs if p["label"] == 1]
    print(f"Total hallucinations (label=1): {len(hallucinations)}")
    print()

    for name, path in MODELS.items():
        if not path.exists():
            print(f"{name}: not found at {path}")
            continue

        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        cat_tp: dict[str, int] = defaultdict(int)
        cat_fn: dict[str, int] = defaultdict(int)
        cat_fp: dict[str, int] = defaultdict(int)
        cat_tn: dict[str, int] = defaultdict(int)

        for p in pairs:
            enc = tokenizer.encode(p["context"], p["response"])
            ids = np.array([enc.ids], dtype=np.int64)
            mask = np.array([enc.attention_mask], dtype=np.int64)
            logits = sess.run(None, {"input_ids": ids, "attention_mask": mask})[0][0]
            # DeBERTa NLI: [0: contradiction, 1: entailment, 2: neutral]
            exp = np.exp(logits - np.max(logits))
            probs = exp / np.sum(exp)
            p_ent = float(probs[1])  # index 1 is entailment
            risk = 1.0 - p_ent
            pred = 1 if risk >= 0.50 else 0
            label = p["label"]
            cat = p.get("category", "unknown")

            if label == 1 and pred == 1:
                cat_tp[cat] += 1
            elif label == 1 and pred == 0:
                cat_fn[cat] += 1
            elif label == 0 and pred == 1:
                cat_fp[cat] += 1
            else:
                cat_tn[cat] += 1

        total_tp = sum(cat_tp.values())
        total_fn = sum(cat_fn.values())
        recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) else 0

        print(f"=== {name} (Overall Recall: {recall:.1%}, TP={total_tp}, FN={total_fn}) ===")
        all_cats = sorted(set(list(cat_tp.keys()) + list(cat_fn.keys())))
        for cat in all_cats:
            tp = cat_tp[cat]
            fn = cat_fn[cat]
            cat_rec = tp / (tp + fn) if (tp + fn) else 0.0
            print(f"  {cat:<25}: Recall {cat_rec:>5.1%} ({tp:>2}/{tp+fn:>2} caught, {fn:>2} missed)")
        print()

if __name__ == "__main__":
    main()

"""Run FP32 PyTorch reference vs INT8 ONNX on the held-out set (300 pairs).
Computes metrics and 95% Wilson confidence intervals.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

DATASET_DIR = Path(__file__).parent.parent / "tests" / "golden_dataset"
HELD_OUT_PATH = DATASET_DIR / "held_out_pairs.jsonl"


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - margin), min(1.0, centre + margin)


def eval_int8(pairs: list[dict]) -> dict:
    from halogaurd import Firewall
    fw = Firewall(mode="entailment")
    correct = 0
    tp = fp = fn = tn = 0
    latencies: list[float] = []

    for p in pairs:
        t0 = time.perf_counter()
        res = fw.check("check", p["response"], context=p["context"])
        latencies.append((time.perf_counter() - t0) * 1000)
        pred = 0 if res.verdict == "PASS" else 1
        label = p["label"]
        if pred == label:
            correct += 1
        if label == 1 and pred == 1:
            tp += 1
        elif label == 0 and pred == 1:
            fp += 1
        elif label == 1 and pred == 0:
            fn += 1
        else:
            tn += 1

    n = len(pairs)
    acc = correct / n
    lo, hi = wilson_ci(correct, n)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    latencies.sort()
    return {
        "model": "INT8 ONNX (DeBERTa-v3-small)",
        "n": n,
        "correct": correct,
        "accuracy": round(acc, 4),
        "ci_95": [round(lo, 4), round(hi, 4)],
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "p50_ms": round(latencies[n // 2], 1),
        "p95_ms": round(latencies[int(n * 0.95)], 1),
        "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


def eval_fp32(pairs: list[dict]) -> dict:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model_id = "cross-encoder/nli-deberta-v3-small"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id)
    model.eval()

    # DeBERTa-v3-small cross-encoder label mapping:
    # 0: contradiction, 1: entailment, 2: neutral (or check config)
    id2label = model.config.id2label
    entail_idx = [i for i, lbl in id2label.items() if lbl.lower() == "entailment"][0]

    correct = 0
    tp = fp = fn = tn = 0
    latencies: list[float] = []

    for p in pairs:
        t0 = time.perf_counter()
        inputs = tokenizer(
            p["context"],
            p["response"],
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )
        with torch.no_grad():
            logits = model(**inputs).logits[0]
            probs = torch.softmax(logits, dim=-1)
            entail_prob = float(probs[entail_idx])
            risk = 1.0 - entail_prob

        latencies.append((time.perf_counter() - t0) * 1000)
        # Using same threshold as Firewall default (threshold=0.7)
        pred = 0 if risk < 0.7 else 1
        label = p["label"]
        if pred == label:
            correct += 1
        if label == 1 and pred == 1:
            tp += 1
        elif label == 0 and pred == 1:
            fp += 1
        elif label == 1 and pred == 0:
            fn += 1
        else:
            tn += 1

    n = len(pairs)
    acc = correct / n
    lo, hi = wilson_ci(correct, n)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    latencies.sort()
    return {
        "model": "FP32 PyTorch Reference",
        "n": n,
        "correct": correct,
        "accuracy": round(acc, 4),
        "ci_95": [round(lo, 4), round(hi, 4)],
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "p50_ms": round(latencies[n // 2], 1),
        "p95_ms": round(latencies[int(n * 0.95)], 1),
        "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


def main() -> None:
    pairs = [json.loads(line) for line in HELD_OUT_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"Loaded {len(pairs)} pairs from {HELD_OUT_PATH}")

    # Check which mode to run based on arg
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"

    results = {}
    if mode in ("int8", "all"):
        print("\n--- Evaluating INT8 ONNX ---", flush=True)
        results["int8"] = eval_int8(pairs)
        print(json.dumps(results["int8"], indent=2))

    if mode in ("fp32", "all"):
        print("\n--- Evaluating FP32 PyTorch Reference ---", flush=True)
        results["fp32"] = eval_fp32(pairs)
        print(json.dumps(results["fp32"], indent=2))

    out_file = DATASET_DIR / f"held_out_{mode}_results.json"
    out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved metrics to {out_file}")


if __name__ == "__main__":
    main()

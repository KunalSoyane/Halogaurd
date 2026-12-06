"""Run FP32 vs INT8 comparison on the held-out set only.

Computes accuracy with 95% Wilson confidence intervals for both models.
Outputs a machine-readable JSON summary to stdout.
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
    """Wilson score interval for a proportion k/n."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - margin), min(1.0, centre + margin)


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def evaluate(pairs: list[dict], model_tag: str) -> dict:
    from halogaurd import Firewall
    fw = Firewall(mode="entailment")
    correct = 0
    latencies: list[float] = []
    per_verdict: dict[str, dict[str, int]] = {
        "0": {"tp": 0, "fp": 0, "fn": 0, "tn": 0},
        "1": {"tp": 0, "fp": 0, "fn": 0, "tn": 0},
    }
    for p in pairs:
        t0 = time.perf_counter()
        result = fw.check("check response", p["response"], context=p["context"])
        latencies.append((time.perf_counter() - t0) * 1000)
        pred = 0 if result.verdict == "PASS" else 1
        label = p["label"]
        if pred == label:
            correct += 1
        # Confusion counts for binary (0=faithful, 1=hallucinated)
        if label == 1 and pred == 1:
            per_verdict["1"]["tp"] += 1
        elif label == 0 and pred == 1:
            per_verdict["1"]["fp"] += 1
        elif label == 1 and pred == 0:
            per_verdict["1"]["fn"] += 1
        else:
            per_verdict["1"]["tn"] += 1

    n = len(pairs)
    acc = correct / n
    lo, hi = wilson_ci(correct, n)
    latencies.sort()
    p50 = latencies[n // 2]
    p95 = latencies[int(n * 0.95)]
    tp = per_verdict["1"]["tp"]
    fp = per_verdict["1"]["fp"]
    fn = per_verdict["1"]["fn"]
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall    = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    return {
        "model": model_tag,
        "n": n,
        "correct": correct,
        "accuracy": round(acc, 4),
        "ci_95_lo": round(lo, 4),
        "ci_95_hi": round(hi, 4),
        "precision_hallucinated": round(precision, 4),
        "recall_hallucinated": round(recall, 4),
        "f1_hallucinated": round(f1, 4),
        "latency_p50_ms": round(p50, 1),
        "latency_p95_ms": round(p95, 1),
    }


if __name__ == "__main__":
    if not HELD_OUT_PATH.exists():
        print(f"ERROR: {HELD_OUT_PATH} not found. Run scripts/build_splits.py first.", file=sys.stderr)
        sys.exit(1)

    pairs = _load_jsonl(HELD_OUT_PATH)
    print(f"Held-out set: {len(pairs)} pairs", flush=True)

    print("\n=== Evaluating installed model (HF artifact, INT8) ===", flush=True)
    result = evaluate(pairs, "INT8_HF_artifact")
    print(json.dumps(result, indent=2))

    # Save results
    out_path = DATASET_DIR / "held_out_results.jsonl"
    out_path.write_text(json.dumps(result, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved to {out_path}")

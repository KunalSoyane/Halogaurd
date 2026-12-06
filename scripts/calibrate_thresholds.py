import json
from pathlib import Path

import numpy as np

from haloguard import Firewall

adversarial_path = Path("tests/golden_dataset/adversarial_pairs.jsonl")
pairs = [
    json.loads(line)
    for line in adversarial_path.read_text(encoding="utf-8").splitlines()
    if line.strip()
]
fw = Firewall()

data = []
for p in pairs:
    r = fw.check("q", p["response"], context=p["context"])
    data.append({"label": p["label"], "score": r.score, "cat": p.get("category", "")})

scores_0 = [d["score"] for d in data if d["label"] == 0]
scores_1 = [d["score"] for d in data if d["label"] == 1]

print("Faithful (label=0) score percentiles:")
for q in [0, 25, 50, 75, 90, 95, 100]:
    print(f"  p{q:02d}: {np.percentile(scores_0, q):.4f}")

print("\nHallucination (label=1) score percentiles:")
for q in [0, 5, 10, 25, 50, 75, 100]:
    print(f"  p{q:02d}: {np.percentile(scores_1, q):.4f}")

# Threshold grid search for threshold (PASS/FLAG boundary) and block_threshold (FLAG/BLOCK boundary)
best_f1 = 0.0
best_th = 0.0

print("\n--- Threshold Sweep for PASS/FLAG boundary (binary hallucination detection) ---")
print(f"{'Threshold':<10} {'Precision':<10} {'Recall':<10} {'F1':<10} {'Accuracy':<10}")
for th in np.arange(0.1, 0.95, 0.05):
    tp = sum(1 for d in data if d["score"] >= th and d["label"] == 1)
    fp = sum(1 for d in data if d["score"] >= th and d["label"] == 0)
    fn = sum(1 for d in data if d["score"] < th and d["label"] == 1)
    tn = sum(1 for d in data if d["score"] < th and d["label"] == 0)
    prec = tp / (tp + fp) if (tp + fp) else 0
    rec = tp / (tp + fn) if (tp + fn) else 0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0
    acc = (tp + tn) / len(data)
    print(f"{th:<10.2f} {prec:<10.3f} {rec:<10.3f} {f1:<10.3f} {acc:<10.3f}")

print("\n--- BLOCK threshold analysis ---")
# High-confidence hallucinations (we want precision near 100% for BLOCK)
for bth in [0.80, 0.85, 0.88, 0.90, 0.92, 0.95]:
    blocked = [d for d in data if d["score"] >= bth]
    block_precision = sum(1 for d in blocked if d["label"] == 1) / len(blocked) if blocked else 0
    block_fp = sum(1 for d in blocked if d["label"] == 0)
    print(f"Block Threshold {bth:.2f}: {len(blocked)} blocked, precision={block_precision:.1%}, False Blocks={block_fp}")

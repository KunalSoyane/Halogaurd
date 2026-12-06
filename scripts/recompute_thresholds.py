"""Calibrate PASS/FLAG/BLOCK thresholds on tuning set (75 pairs) and verify on held-out set (300 pairs)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from haloguard import Firewall

DATA_DIR = Path(__file__).parent.parent / "tests" / "golden_dataset"
TUNING_PAIRS = [json.loads(l) for l in (DATA_DIR / "tuning_pairs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
HELD_OUT_PAIRS = [json.loads(l) for l in (DATA_DIR / "held_out_pairs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

fw = Firewall(mode="entailment")

def get_scores_and_labels(pairs: list[dict]):
    scores = []
    labels = []
    for p in pairs:
        res = fw.check("check", p["response"], context=p["context"])
        scores.append(res.score)
        labels.append(p["label"])
    return np.array(scores), np.array(labels)

print("Scoring tuning set (75 pairs)...")
tuning_scores, tuning_labels = get_scores_and_labels(TUNING_PAIRS)

print("Scoring held-out set (300 pairs)...")
held_out_scores, held_out_labels = get_scores_and_labels(HELD_OUT_PAIRS)

# Calibration grid search on tuning set
# Minimize cost / maximize F1 while keeping FPR low
best_f1 = 0.0
best_thresh = 0.5
thresholds = np.linspace(0.1, 0.9, 81)

for th in thresholds:
    preds = (tuning_scores >= th).astype(int)
    tp = np.sum((tuning_labels == 1) & (preds == 1))
    fp = np.sum((tuning_labels == 0) & (preds == 1))
    fn = np.sum((tuning_labels == 1) & (preds == 0))
    tn = np.sum((tuning_labels == 0) & (preds == 0))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
    if f1 > best_f1:
        best_f1 = f1
        best_thresh = th

print("\n--- TUNING SET CALIBRATION ---")
print(f"Optimal risk threshold for binary flag/block: {best_thresh:.2f} (F1: {best_f1:.4f})")

# Evaluate PASS / FLAG / BLOCK tiers:
# PASS: risk < threshold_flag
# FLAG: threshold_flag <= risk < threshold_block
# BLOCK: risk >= threshold_block
# Default in HaloGuard: pass_threshold=0.30, block_threshold=0.70 (or flag at 0.70, block at 0.90)
# Let's check accuracy on tuning and held-out across candidate threshold configurations:
configs = [
    ("Default (PASS < 0.70, BLOCK >= 0.90)", 0.70, 0.90),
    ("Calibrated (PASS < 0.65, BLOCK >= 0.85)", 0.65, 0.85),
    ("Strict (PASS < 0.50, BLOCK >= 0.80)", 0.50, 0.80),
]

for name, th_flag, _th_block in configs:
    print(f"\nEvaluating Config: {name}")
    for split_name, scores, labels in [("Tuning (75)", tuning_scores, tuning_labels), ("Held-out (300)", held_out_scores, held_out_labels)]:
        preds = (scores >= th_flag).astype(int)
        tp = int(np.sum((labels == 1) & (preds == 1)))
        fp = int(np.sum((labels == 0) & (preds == 1)))
        fn = int(np.sum((labels == 1) & (preds == 0)))
        tn = int(np.sum((labels == 0) & (preds == 0)))
        acc = (tp + tn) / len(labels) * 100
        rec = tp / (tp + fn) * 100 if (tp + fn) > 0 else 0
        prec = tp / (tp + fp) * 100 if (tp + fp) > 0 else 0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
        print(f"  {split_name:<16} | Acc: {acc:.2f}% | Rec: {rec:.2f}% | Prec: {prec:.2f}% | F1: {f1:.2f}% (TP={tp}, FP={fp}, FN={fn}, TN={tn})")

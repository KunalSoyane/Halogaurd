"""Evaluate shipped INT8 artifact on idx 19 and held-out recall."""
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

# Ensure local src is in path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from halogaurd import Firewall


def main():
    print(f"=== ONNXRUNTIME VERSION: {ort.__version__} | NUMPY: {np.__version__} ===")
    fw = Firewall(mode="entailment")

    # 1. Adversarial idx 19
    adv_path = Path("tests/golden_dataset/adversarial_pairs.jsonl")
    adv_pairs = [json.loads(l) for l in adv_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    p19 = adv_pairs[19]
    res19 = fw.check("check", p19["response"], context=p19["context"])
    print(f"idx 19 verdict: {res19.verdict} | risk score: {res19.score:.4f} (expected BLOCK/FLAG, risk>=0.70)")

    # 2. Held-out recall (155 positive hallucinations)
    held_path = Path("tests/golden_dataset/held_out_pairs.jsonl")
    held_pairs = [json.loads(l) for l in held_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    positives = [p for p in held_pairs if p["label"] == 1]
    tp = 0
    for p in positives:
        res = fw.check("check", p["response"], context=p["context"])
        if res.verdict in ("FLAG", "BLOCK"):
            tp += 1
    recall = tp / len(positives) * 100.0
    print(f"Held-out recall: {recall:.2f}% ({tp}/{len(positives)})")

if __name__ == "__main__":
    main()

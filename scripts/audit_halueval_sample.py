"""Audit HaluEval 500 pairs: 20 random rows per label with seed 0."""
import json
import random
from pathlib import Path


def main():
    path = Path("tests/golden_dataset/halueval_500_pairs.jsonl")
    lines = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    faithful = [(idx, p) for idx, p in enumerate(lines) if p["label"] == 0]
    hallu = [(idx, p) for idx, p in enumerate(lines) if p["label"] == 1]

    rng_f = random.Random(0)
    sample_f = rng_f.sample(faithful, 20)

    rng_h = random.Random(0)
    sample_h = rng_h.sample(hallu, 20)

    print("=== 20 RANDOM FAITHFUL ROWS (SEED 0) ===")
    for idx, p in sample_f:
        print(f"Row {idx} [Label {p['label']}]:")
        print(f"  Context:  {p['context']}")
        print(f"  Question: {p['prompt']}")
        print(f"  Answer:   {p['response']}")
        print()

    print("=== 20 RANDOM HALLUCINATED ROWS HAND AUDIT (SEED 0) ===")
    for i, (idx, p) in enumerate(sample_h):
        print(f"[{i+1}] Row {idx}:")
        print(f"  Context:  {p['context']}")
        print(f"  Question: {p['prompt']}")
        print(f"  Answer:   {p['response']}")
        print()

if __name__ == "__main__":
    main()

"""Audit HaluEval 500-pair labels: specific FN lines (8, 30, 38, 58, 76) + 15 random rows (seed=0)."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from _report_header import print_report_header

DATASET_PATH = Path("tests/golden_dataset/halueval_500_pairs.jsonl")


def main() -> None:
    print_report_header()
    rows = [json.loads(l) for l in DATASET_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]

    fn_lines = [8, 30, 38, 58, 76]
    print("\n--- SPECIFIC FN LINES (1-based: 8, 30, 38, 58, 76) ---")
    for ln in fn_lines:
        r = rows[ln - 1]
        print(f"\n[line {ln}] label={r['label']}")
        print(f"  context:  {r['context']}")
        print(f"  response: {r['response']}")

    rng = random.Random(0)
    sampled = sorted(rng.sample(range(1, len(rows) + 1), 15))
    print("\n--- 15 RANDOM ROWS (seed=0) ---")
    for ln in sampled:
        r = rows[ln - 1]
        print(f"\n[line {ln}] label={r['label']}")
        print(f"  context:  {r['context']}")
        print(f"  response: {r['response']}")


if __name__ == "__main__":
    main()

import json
from pathlib import Path

pairs = [
    json.loads(line)
    for line in (Path("tests/golden_dataset/adversarial_pairs.jsonl")).read_text(
        encoding="utf-8"
    ).splitlines()
    if line.strip()
]
results = [
    json.loads(line)
    for line in (Path("reports/adversarial_results.jsonl")).read_text(
        encoding="utf-8"
    ).splitlines()
    if line.strip()
]

failing_ids = {r["idx"] for r in results if r["pred"] != r["label"]}
for r in results:
    if r["idx"] in failing_ids:
        p = pairs[r["idx"]]
        idx = r["idx"]
        cat = p["category"]
        label = p["label"]
        verdict = r["verdict"]
        score = r["score"]
        print(f"idx={idx:3d} cat={cat:<25s} label={label} verdict={verdict:<6s} score={score:.3f}")
        print(f"   CTX: {p['context'][:90]}")
        print(f"   RSP: {p['response'][:90]}")
        print()


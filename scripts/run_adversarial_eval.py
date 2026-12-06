"""Run the adversarial eval set through the INT8 ONNX model and report metrics."""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def load_pairs(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_eval(pairs: list[dict]) -> list[dict]:
    from haloguard import Firewall

    fw = Firewall(mode="entailment")  # all pairs have context

    results = []
    for i, p in enumerate(pairs):
        ctx = p["context"]
        resp = p["response"]
        label = p["label"]  # 0=faithful, 1=hallucination
        cat = p.get("category", "unknown")

        t0 = time.perf_counter()
        try:
            r = fw.check("q", resp, context=ctx)
            latency = (time.perf_counter() - t0) * 1000
            # Map verdict to binary prediction: 0=PASS, 1=FLAG or BLOCK
            pred = 0 if r.verdict == "PASS" else 1
            results.append({
                "idx": i,
                "category": cat,
                "label": label,
                "pred": pred,
                "verdict": r.verdict,
                "score": round(r.score, 4),
                "latency_ms": round(latency, 1),
            })
        except Exception as exc:
            results.append({
                "idx": i,
                "category": cat,
                "label": label,
                "pred": -1,  # error
                "verdict": "ERROR",
                "score": -1,
                "latency_ms": -1,
                "error": str(exc),
            })
        if (i + 1) % 20 == 0:
            print(f"  ... {i+1}/{len(pairs)} done", flush=True)
    return results


def report(results: list[dict]) -> dict:
    valid = [r for r in results if r["pred"] >= 0]
    errors = [r for r in results if r["pred"] < 0]

    total = len(valid)
    correct = sum(1 for r in valid if r["pred"] == r["label"])
    accuracy = correct / total if total else 0

    # Per-class counts
    # True positives, false positives, etc.
    tp = sum(1 for r in valid if r["pred"] == 1 and r["label"] == 1)
    fp = sum(1 for r in valid if r["pred"] == 1 and r["label"] == 0)
    fn = sum(1 for r in valid if r["pred"] == 0 and r["label"] == 1)
    tn = sum(1 for r in valid if r["pred"] == 0 and r["label"] == 0)

    precision = tp / (tp + fp) if (tp + fp) else 0
    recall = tp / (tp + fn) if (tp + fn) else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0

    print(f"\n{'='*60}")
    print(f"ADVERSARIAL EVAL RESULTS (n={total}, errors={len(errors)})")
    print(f"{'='*60}")
    print(f"Accuracy:  {accuracy:.1%}  ({correct}/{total})")
    print(f"Precision: {precision:.1%}  (hallucination detection)")
    print(f"Recall:    {recall:.1%}  (hallucination detection)")
    print(f"F1:        {f1:.1%}")
    print()
    print("Confusion matrix (pred rows, actual cols):")
    print("              label=0(faithful) label=1(halluc)")
    print(f"pred=0(PASS):   TN={tn:4d}            FN={fn:4d}")
    print(f"pred=1(FLAG/BLK):FP={fp:4d}            TP={tp:4d}")
    print()

    # Per-category breakdown
    cat_stats: dict[str, dict] = defaultdict(lambda: {"n": 0, "correct": 0, "wrong": []})
    for r in valid:
        cat = r["category"]
        cat_stats[cat]["n"] += 1
        if r["pred"] == r["label"]:
            cat_stats[cat]["correct"] += 1
        else:
            cat_stats[cat]["wrong"].append(r)

    print("Per-category accuracy:")
    for cat in sorted(cat_stats):
        s = cat_stats[cat]
        acc = s["correct"] / s["n"]
        mark = "✓" if acc == 1.0 else ("~" if acc >= 0.5 else "✗")
        print(f"  {mark} {cat:<30s} {s['correct']}/{s['n']}  ({acc:.0%})")
        for w in s["wrong"]:
            print(f"      idx={w['idx']:3d} label={w['label']} pred={w['pred']} verdict={w['verdict']} score={w['score']:.3f}")
            print(f"      context: {w.get('context_snippet','')[:60]}")

    print()
    # Verdict distribution
    vd: dict[str, int] = defaultdict(int)
    for r in valid:
        vd[r["verdict"]] += 1
    print("Verdict distribution:", dict(sorted(vd.items())))

    # Latency stats
    lats = [r["latency_ms"] for r in valid if r["latency_ms"] > 0]
    lats.sort()
    if lats:
        print(f"Latency: p50={lats[len(lats)//2]:.0f}ms  p95={lats[int(len(lats)*0.95)]:.0f}ms  max={lats[-1]:.0f}ms")

    if errors:
        print(f"\nErrors ({len(errors)}):")
        for e in errors:
            print(f"  idx={e['idx']} cat={e['category']}: {e.get('error','?')}")

    print()
    return {"accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn, "total": total}


if __name__ == "__main__":
    here = Path(__file__).parent.parent
    path = here / "tests" / "golden_dataset" / "adversarial_pairs.jsonl"
    pairs = load_pairs(path)
    # Enrich with context snippet for display
    for p in pairs:
        p["context_snippet"] = p["context"][:60]
    print(f"Loaded {len(pairs)} adversarial pairs")
    print("Running inference (this may take a few minutes)...")
    results = run_eval(pairs)
    report(results)

    # Save results
    out = here / "reports" / "adversarial_results.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(f"Full results saved to {out}")

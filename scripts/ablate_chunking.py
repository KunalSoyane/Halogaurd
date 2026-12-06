"""Ablation study for chunking strategies on tuning and held-out sets."""
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import psutil

# Ensure src is on sys.path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from haloguard import Firewall
from haloguard.scorers import entailment

DATA_DIR = Path(__file__).parent.parent / "tests" / "golden_dataset"
TUNING_PAIRS = [json.loads(l) for l in (DATA_DIR / "tuning_pairs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
HELD_OUT_PAIRS = [json.loads(l) for l in (DATA_DIR / "held_out_pairs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

def run_evaluation(mode: str, pairs: list[dict]):
    """
    mode in:
      - 'off': no chunking (CHUNK_TOKEN_THRESHOLD = 999999)
      - 'max_entailment': chunk on token_count > 450, max entailment
      - 'contradiction_veto': chunk on token_count > 450, max entailment with contradiction veto
    """
    proc = psutil.Process(os.getpid())
    gc.collect()
    start_rss = proc.memory_info().rss / (1024 * 1024)
    peak_rss = start_rss

    fw = Firewall(mode="entailment")
    # Warmup 5 calls
    for p in pairs[:5]:
        fw.check("warmup", p["response"], context=p["context"])

    latencies = []
    tp = fp = fn = tn = 0

    for p in pairs:
        # Patch the scoring logic according to mode
        ctx = p["context"]
        resp = p["response"]
        lbl = p["label"]

        t0 = time.perf_counter()
        
        _, tokenizer, _ = entailment._load_session()
        enc = tokenizer.encode(ctx, resp)
        token_count = len(enc.ids)

        if mode == "off" or token_count <= 450:
            probs = entailment.predict_nli([(ctx, resp)])[0]
            ent = probs["entailment"]
            risk = min(1.0, max(0.0, 1.0 - ent))
        elif mode == "max_entailment":
            chunks = entailment.chunk_context(ctx, window=3, step=2)
            all_probs = entailment.predict_nli([(c, resp) for c in chunks])
            best = max(range(len(all_probs)), key=lambda k: all_probs[k]["entailment"])
            ent = all_probs[best]["entailment"]
            risk = min(1.0, max(0.0, 1.0 - ent))
        elif mode == "contradiction_veto":
            chunks = entailment.chunk_context(ctx, window=3, step=2)
            all_probs = entailment.predict_nli([(c, resp) for c in chunks])
            best = max(range(len(all_probs)), key=lambda k: all_probs[k]["entailment"])
            ent = all_probs[best]["entailment"]
            # Veto if any chunk has strong contradiction (> 0.7)
            contra = max(pr["contradiction"] for pr in all_probs)
            if contra > 0.7:
                risk = max(min(1.0, max(0.0, 1.0 - ent)), contra)
            else:
                risk = min(1.0, max(0.0, 1.0 - ent))
        
        dt = (time.perf_counter() - t0) * 1000.0
        latencies.append(dt)

        cur_rss = proc.memory_info().rss / (1024 * 1024)
        if cur_rss > peak_rss:
            peak_rss = cur_rss

        pred = 0 if risk < 0.70 else 1
        if lbl == 1 and pred == 1: tp += 1
        elif lbl == 0 and pred == 1: fp += 1
        elif lbl == 1 and pred == 0: fn += 1
        else: tn += 1

    acc = (tp + tn) / len(pairs) * 100
    rec = tp / (tp + fn) * 100 if (tp + fn) else 0.0
    p50 = float(np.percentile(latencies, 50))
    p95 = float(np.percentile(latencies, 95))
    return {
        "acc": acc,
        "rec": rec,
        "p50_ms": p50,
        "p95_ms": p95,
        "peak_rss_mb": peak_rss,
    }

from typing import Any

print("Running Chunking Ablation on Tuning Set (75 pairs) and Held-out Set (300 pairs)...")
results: dict[str, Any] = {}
for dataset_name, dataset in [("tuning", TUNING_PAIRS), ("held_out", HELD_OUT_PAIRS)]:
    results[dataset_name] = {}
    print(f"\n--- {dataset_name.upper()} SET ({len(dataset)} pairs) ---")
    for strategy in ["off", "max_entailment", "contradiction_veto"]:
        res = run_evaluation(strategy, dataset)
        results[dataset_name][strategy] = res
        print(f"Strategy: {strategy:<20} | Acc: {res['acc']:.2f}% | Rec: {res['rec']:.2f}% | p50: {res['p50_ms']:.2f}ms | p95: {res['p95_ms']:.2f}ms | Peak RSS: {res['peak_rss_mb']:.1f}MB")

Path("scripts/chunking_ablation_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
print("\nAblation complete. Saved to scripts/chunking_ablation_results.json")

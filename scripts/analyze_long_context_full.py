"""Full long-context (66-pair) analysis: domain distribution, token counts, per-pair CSV,
confusion matrices, position accuracy, FP32 vs INT8 reconciliation, and seed=0 audit sample.
"""
from __future__ import annotations

import csv
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).parent))
from _report_header import print_report_header

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from halogaurd.scorers.entailment import chunk_context

CACHE_DIR = Path("C:/Users/Kunal/AppData/Local/haloguard/haloguard/Cache/models/nli-deberta-v3-small")
DATASET_PATH = Path("tests/golden_dataset/long_context_pairs.jsonl")
MODELS: dict[str, Path] = {
    "FP32-ORT": CACHE_DIR / "model.onnx",
    "shipped": CACHE_DIR / "model_quantized.onnx",
    "gather-int8": Path("tmp_fresh_gather_v2/model_quantized.onnx"),
}


def score_one(
    sess: ort.InferenceSession, tok: Tokenizer, ctx: str, resp: str, chunk: bool
) -> tuple[float, str, float, float, float, int, int]:
    enc = tok.encode(ctx, resp)
    if not chunk or len(enc.ids) <= 450:
        c_list = [ctx]
    else:
        c_list = chunk_context(ctx, window=3, step=2)

    best_idx = 0
    best_probs = (0.0, 0.0, 0.0)
    max_ent = -1.0
    for idx, c in enumerate(c_list):
        e = tok.encode(c, resp)
        ids = np.array([e.ids[:512]], dtype=np.int64)
        m = np.array([e.attention_mask[:512]], dtype=np.int64)
        logits = sess.run(None, {"input_ids": ids, "attention_mask": m})[0][0]
        mx = max(float(x) for x in logits)
        exps = [math.exp(float(x) - mx) for x in logits]
        tot = sum(exps)
        probs = [x / tot for x in exps]
        ent, neu, con = probs[1], probs[2], probs[0]
        if ent > max_ent:
            max_ent = ent
            best_idx = idx
            best_probs = (ent, neu, con)

    risk = min(1.0, max(0.0, 1.0 - best_probs[0]))
    v = "PASS" if risk < 0.70 else ("FLAG" if risk < 0.90 else "BLOCK")
    return risk, v, best_probs[0], best_probs[1], best_probs[2], len(c_list), best_idx


def main() -> None:
    print_report_header(MODELS)
    pairs = [json.loads(l) for l in DATASET_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    tok = Tokenizer.from_file(str(CACHE_DIR / "tokenizer.json"))

    # Domain distribution
    domains = Counter(p.get("domain", "unknown") for p in pairs)
    positions = Counter(p.get("position", "unknown") for p in pairs)
    labels = Counter(p["label"] for p in pairs)
    print("\n--- LONG-CONTEXT DATASET SUMMARY (N=66) ---")
    print(f"Labels:    {dict(labels)}")
    print(f"Positions: {dict(positions)}")
    print(f"Domains ({len(domains)} unique): {dict(domains)}")

    print("\n--- ALL 66 PAIRS (id, label, position, domain, token_count) ---")
    token_counts: list[int] = []
    for i, p in enumerate(pairs):
        tc = len(tok.encode(p["context"], p["response"]).ids)
        token_counts.append(tc)
        print(
            f"  id={i:>2} label={p['label']} pos={p.get('position','?'):<6} "
            f"domain={p.get('domain','?'):<25} tokens={tc}"
        )
    print(f"Token stats: min={min(token_counts)}, max={max(token_counts)}, mean={sum(token_counts)/len(token_counts):.1f}")

    csv_rows: list[dict[str, Any]] = []
    for m_name, m_path in MODELS.items():
        sess = ort.InferenceSession(str(m_path), providers=["CPUExecutionProvider"])
        print(f"\n=== MODEL: {m_name} ===")
        for chunk_mode in (False, True):
            mode_name = "chunked" if chunk_mode else "unchunked"
            tp = fp = fn = tn = 0
            pos_cm: dict[str, dict[str, int]] = {
                pos: {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
                for pos in ("head", "middle", "tail")
            }
            for i, p in enumerate(pairs):
                risk, v, ent, neu, con, n_chunks, best_idx = score_one(
                    sess, tok, p["context"], p["response"], chunk=chunk_mode
                )
                pred = 0 if v == "PASS" else 1
                lbl = p["label"]
                pos = p.get("position", "unknown")
                if lbl == 1 and pred == 1:
                    tp += 1
                    pos_cm[pos]["tp"] += 1
                elif lbl == 0 and pred == 1:
                    fp += 1
                    pos_cm[pos]["fp"] += 1
                elif lbl == 1 and pred == 0:
                    fn += 1
                    pos_cm[pos]["fn"] += 1
                else:
                    tn += 1
                    pos_cm[pos]["tn"] += 1

                csv_rows.append({
                    "id": i,
                    "model": m_name,
                    "mode": mode_name,
                    "label": lbl,
                    "position": pos,
                    "domain": p.get("domain", "unknown"),
                    "type": p.get("type", "unknown"),
                    "token_count": token_counts[i],
                    "n_chunks": n_chunks,
                    "best_chunk_idx": best_idx,
                    "pred": pred,
                    "verdict": v,
                    "risk": f"{risk:.6f}",
                    "p_entail": f"{ent:.6f}",
                    "p_neutral": f"{neu:.6f}",
                    "p_contra": f"{con:.6f}",
                })

            acc = (tp + tn) / len(pairs) * 100.0
            rec = tp / (tp + fn) * 100.0 if (tp + fn) else 0.0
            print(f"  [{mode_name:<9}] Acc={acc:5.2f}% ({tp+tn}/{len(pairs)}) Rec={rec:5.2f}% | TP={tp} FP={fp} FN={fn} TN={tn}")
            for pos in ("head", "middle", "tail"):
                c = pos_cm[pos]
                ptot = c["tp"] + c["fp"] + c["fn"] + c["tn"]
                pacc = (c["tp"] + c["tn"]) / ptot * 100.0 if ptot else 0.0
                print(
                    f"    {pos:<6}: Acc={pacc:5.2f}% ({c['tp']+c['tn']}/{ptot}) | "
                    f"TP={c['tp']} FP={c['fp']} FN={c['fn']} TN={c['tn']}"
                )

    out_csv = Path("reports/long_context_predictions.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    print(f"\nSaved {len(csv_rows)} rows to {out_csv}")

    # Reconciliation: FP32-ORT vs shipped (chunked) disagreements
    print("\n--- CHUNKED FP DISAGREEMENTS: FP32-ORT vs SHIPPED ---")
    fp32_c = {r["id"]: r for r in csv_rows if r["model"] == "FP32-ORT" and r["mode"] == "chunked"}
    ship_c = {r["id"]: r for r in csv_rows if r["model"] == "shipped" and r["mode"] == "chunked"}
    for idx in sorted(fp32_c):
        a, b = fp32_c[idx], ship_c[idx]
        if a["pred"] != b["pred"]:
            print(
                f"  id={idx:>2} label={a['label']} pos={a['position']:<6} | "
                f"FP32: {a['verdict']} (risk={a['risk']}, ent={a['p_entail']}) | "
                f"shipped: {b['verdict']} (risk={b['risk']}, ent={b['p_entail']})"
            )

    # Seed 0 hand-check sample of 10 pairs across domains
    print("\n--- SEED=0 RANDOM SAMPLE OF 10 PAIRS FOR HAND-CHECK ---")
    rng = random.Random(0)
    sampled_ids = sorted(rng.sample(range(len(pairs)), 10))
    for idx in sampled_ids:
        p = pairs[idx]
        print(f"\nid={idx} domain={p.get('domain')} pos={p.get('position')} label={p['label']} type={p.get('type')}")
        print(f"  response: {p['response']}")
        print(f"  context:  {p['context']}")


if __name__ == "__main__":
    main()

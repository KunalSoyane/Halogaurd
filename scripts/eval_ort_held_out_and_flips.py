"""Evaluate shipped, FP32-ORT, and gather-int8 on held-out (300) and adversarial flip cases (19, 33, 61)."""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).parent))
from _report_header import print_report_header

CACHE_DIR = Path("C:/Users/Kunal/AppData/Local/haloguard/haloguard/Cache/models/nli-deberta-v3-small")
HELD_OUT_PATH = Path("tests/golden_dataset/held_out_pairs.jsonl")
ADV_PATH = Path("tests/golden_dataset/adversarial_pairs.jsonl")
OUT_DIR = Path("reports")

MODELS = {
    "shipped": CACHE_DIR / "model_quantized.onnx",
    "FP32-ORT": CACHE_DIR / "model.onnx",
    "gather-int8": Path("tmp_fresh_gather/model_quantized.onnx"),
}


def run_pair(sess: ort.InferenceSession, tok: Tokenizer, ctx: str, resp: str) -> tuple[float, str]:
    enc = tok.encode(ctx, resp)
    ids = np.array([enc.ids[:512]], dtype=np.int64)
    mask = np.array([enc.attention_mask[:512]], dtype=np.int64)
    logits = sess.run(None, {"input_ids": ids, "attention_mask": mask})[0][0]
    m = max(float(x) for x in logits)
    exps = [math.exp(float(x) - m) for x in logits]
    ent = exps[1] / sum(exps)
    risk = 1.0 - ent
    verdict = "PASS" if risk < 0.70 else ("FLAG" if risk < 0.90 else "BLOCK")
    return risk, verdict


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print_report_header(MODELS)
    ort_tag = ort.__version__.replace(".", "")
    tok = Tokenizer.from_file(str(CACHE_DIR / "tokenizer.json"))
    held_out = [json.loads(l) for l in HELD_OUT_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    adv = [json.loads(l) for l in ADV_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]

    print(f"\n=== HELD-OUT (N={len(held_out)}) & FLIP CASES UNDER ORT {ort.__version__} (numpy {np.__version__}) ===")
    for m_name, m_path in MODELS.items():
        if not m_path.exists():
            print(f"  {m_name}: MISSING ({m_path})")
            continue
        sess = ort.InferenceSession(str(m_path), providers=["CPUExecutionProvider"])
        tp = fp = fn = tn = 0
        rows_csv = []
        for idx, p in enumerate(held_out):
            risk, verdict = run_pair(sess, tok, p["context"], p["response"])
            pred = 0 if verdict == "PASS" else 1
            lbl = p["label"]
            if lbl == 1 and pred == 1:
                tp += 1
            elif lbl == 0 and pred == 1:
                fp += 1
            elif lbl == 1 and pred == 0:
                fn += 1
            else:
                tn += 1
            rows_csv.append({"idx": idx, "label": lbl, "pred": pred, "verdict": verdict, "risk": f"{risk:.6f}"})

        csv_path = OUT_DIR / f"held_out_{m_name}_ort{ort_tag}.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["idx", "label", "pred", "verdict", "risk"])
            w.writeheader()
            w.writerows(rows_csv)

        rec = tp / (tp + fn)
        acc = (tp + tn) / len(held_out)
        print(
            f"  {m_name:<12} | Acc={acc*100:6.2f}% ({tp+tn}/{len(held_out)}) | "
            f"Rec={rec*100:6.2f}% ({tp}/{tp+fn}) | TP={tp} FP={fp} FN={fn} TN={tn} | csv={csv_path}"
        )
        flips = []
        for fidx in (19, 33, 61):
            r, v = run_pair(sess, tok, adv[fidx]["context"], adv[fidx]["response"])
            flips.append(f"idx{fidx}={v}({r:.4f})")
        print(f"    Flips: {' | '.join(flips)}")


if __name__ == "__main__":
    main()

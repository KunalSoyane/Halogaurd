"""Evaluate model_matmul_only.onnx vs tmp_pos_proj_fp32.onnx under the same ORT version."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).parent))
from _report_header import print_report_header

CACHE = Path("C:/Users/Kunal/AppData/Local/haloguard/haloguard/Cache/models/nli-deberta-v3-small")
MODELS = {
    "model_matmul_only": CACHE / "model_matmul_only.onnx",
    "tmp_pos_proj_fp32": Path("tmp_pos_proj_fp32.onnx"),
}


def run_p(sess: ort.InferenceSession, tok: Tokenizer, ctx: str, resp: str) -> tuple[float, str]:
    e = tok.encode(ctx, resp)
    ids = np.array([e.ids[:512]], dtype=np.int64)
    m = np.array([e.attention_mask[:512]], dtype=np.int64)
    logits = sess.run(None, {"input_ids": ids, "attention_mask": m})[0][0]
    mx = max(float(x) for x in logits)
    exps = [math.exp(float(x) - mx) for x in logits]
    ent = exps[1] / sum(exps)
    risk = 1.0 - ent
    v = "PASS" if risk < 0.70 else ("FLAG" if risk < 0.90 else "BLOCK")
    return risk, v


def main() -> None:
    print_report_header(MODELS)
    tok = Tokenizer.from_file(str(CACHE / "tokenizer.json"))
    held_out = [json.loads(l) for l in Path("tests/golden_dataset/held_out_pairs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    adv = [json.loads(l) for l in Path("tests/golden_dataset/adversarial_pairs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    preds_map: dict[str, list[int]] = {}
    for name, path in MODELS.items():
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        preds = [0 if run_p(sess, tok, it["context"], it["response"])[1] == "PASS" else 1 for it in held_out]
        preds_map[name] = preds
        tp = sum(1 for p, it in zip(preds, held_out) if p == 1 and it["label"] == 1)
        fn = sum(1 for p, it in zip(preds, held_out) if p == 0 and it["label"] == 1)
        fp = sum(1 for p, it in zip(preds, held_out) if p == 1 and it["label"] == 0)
        tn = sum(1 for p, it in zip(preds, held_out) if p == 0 and it["label"] == 0)
        rec = tp / (tp + fn) * 100.0
        acc = (tp + tn) / len(held_out) * 100.0
        adv_corr = sum(1 for it in adv if (0 if run_p(sess, tok, it["context"], it["response"])[1] == "PASS" else 1) == it["label"])
        print(f"{name:<20} | Held-Out Acc={acc:.2f}% Rec={rec:.2f}% (TP={tp} FP={fp} FN={fn} TN={tn}) | Adv={adv_corr}/{len(adv)}")

    diffs = [i for i, (a, b) in enumerate(zip(preds_map["model_matmul_only"], preds_map["tmp_pos_proj_fp32"])) if a != b]
    print(f"Pred disagreements between model_matmul_only and tmp_pos_proj_fp32: {len(diffs)} {diffs}")


if __name__ == "__main__":
    main()

"""Quantize DeBERTa-v3 excluding relative-position projection MatMuls, and evaluate.
Nodes kept FP32:
  - query_proj_1/MatMul
  - key_proj_1/MatMul
  - MatMul_1 (content-to-position attention)
  - MatMul_2 (position-to-content attention)
across all 6 encoder layers (24 nodes total).
All other MatMuls quantized to INT8.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
from tokenizers import Tokenizer

CACHE = Path("C:/Users/Kunal/AppData/Local/haloguard/haloguard/Cache/models/nli-deberta-v3-small")
fp32_model = CACHE / "model.onnx"
output_model = Path("tmp_pos_proj_fp32.onnx")

# Define position projection nodes to exclude
nodes_to_exclude = []
for layer in range(6):
    nodes_to_exclude.extend([
        f"/deberta/encoder/layer.{layer}/attention/self/query_proj_1/MatMul",
        f"/deberta/encoder/layer.{layer}/attention/self/key_proj_1/MatMul",
        f"/deberta/encoder/layer.{layer}/attention/self/MatMul_1",
        f"/deberta/encoder/layer.{layer}/attention/self/MatMul_2",
    ])

print("=" * 80)
print("ITEM 7: POSITION-PROJECTION-ONLY EXCLUSION SWEEP")
print(f"Excluding {len(nodes_to_exclude)} relative-position MatMul nodes from quantization:")
for n in nodes_to_exclude[:8]:
    print(f"  - {n}")
print(f"  ... and {len(nodes_to_exclude)-8} more across layers 2-5")

print("\nQuantizing model...")
quantize_dynamic(
    str(fp32_model),
    str(output_model),
    op_types_to_quantize=["MatMul"],
    nodes_to_exclude=nodes_to_exclude,
    weight_type=QuantType.QInt8,
)
size_mb = output_model.stat().st_size / (1024 * 1024)
print(f"Created {output_model} (Size: {size_mb:.1f} MB)")

# Evaluate on Held-out and Adversarial
tok = Tokenizer.from_file(str(CACHE / "tokenizer.json"))
sess = ort.InferenceSession(str(output_model), providers=["CPUExecutionProvider"])
s_fp32 = ort.InferenceSession(str(fp32_model), providers=["CPUExecutionProvider"])

def run_p(session, ctx, resp):
    e = tok.encode(ctx, resp)
    ids = np.array([e.ids[:512]], dtype=np.int64)
    m = np.array([e.attention_mask[:512]], dtype=np.int64)
    logits = session.run(None, {"input_ids": ids, "attention_mask": m})[0][0]
    exp = [math.exp(x) for x in logits]
    ent = exp[1] / sum(exp)
    risk = 1.0 - ent
    v = "PASS" if risk < 0.70 else ("FLAG" if risk < 0.90 else "BLOCK")
    return risk, v

held_out = [json.loads(l) for l in Path("tests/golden_dataset/held_out_pairs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
adv = [json.loads(l) for l in Path("tests/golden_dataset/adversarial_pairs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

# Reference predictions
ref_preds = [0 if run_p(s_fp32, it["context"], it["response"])[1] == "PASS" else 1 for it in held_out]

# Model predictions
preds = [0 if run_p(sess, it["context"], it["response"])[1] == "PASS" else 1 for it in held_out]
tp = sum(1 for p, it in zip(preds, held_out) if p == 1 and it["label"] == 1)
fn = sum(1 for p, it in zip(preds, held_out) if p == 0 and it["label"] == 1)
fp = sum(1 for p, it in zip(preds, held_out) if p == 1 and it["label"] == 0)
tn = sum(1 for p, it in zip(preds, held_out) if p == 0 and it["label"] == 0)
rec = tp / (tp + fn) * 100.0
acc = (tp + tn) / len(held_out) * 100.0
agree = sum(1 for a, b in zip(preds, ref_preds) if a == b) / len(held_out) * 100.0

adv_corr = sum(1 for it in adv if (0 if run_p(sess, it["context"], it["response"])[1] == "PASS" else 1) == it["label"])
adv_acc = adv_corr / len(adv) * 100.0

print("\n--- RESULTS FOR POSITION-PROJECTION-EXCLUDED INT8 ---")
print(f"Size:              {size_mb:.1f} MB (vs 541.7 MB FP32)")
print(f"Held-Out Recall:   {rec:.2f}% ({tp}/{tp+fn})")
print(f"Held-Out Acc:      {acc:.2f}% (TP={tp}, FP={fp}, FN={fn}, TN={tn})")
print(f"FP32 Agreement:    {agree:.2f}% ({sum(1 for a, b in zip(preds, ref_preds) if a == b)}/{len(held_out)})")
print(f"Adversarial Acc:   {adv_acc:.2f}% ({adv_corr}/{len(adv)})")

print("\n--- CRITICAL FLIP CASES ---")
for idx in [19, 33, 61]:
    it = adv[idx]
    r, v = run_p(sess, it["context"], it["response"])
    print(f"  idx {idx} (ground truth label={it['label']}): verdict={v} (risk={r:.4f})")

# Retain artifact for comparison
print(f"\nArtifact retained at {output_model} (Size: {size_mb:.1f} MB)")

"""Evaluate gate results and adversarial flip cases on current onnxruntime version."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

CACHE = Path("C:/Users/Kunal/AppData/Local/haloguard/haloguard/Cache/models/nli-deberta-v3-small")
tok = Tokenizer.from_file(str(CACHE / "tokenizer.json"))

print(f"PYTHON: {sys.version.split()[0]}")
print(f"ORT VERSION: {ort.__version__}")

def run_p(sess, ctx, resp):
    e = tok.encode(ctx, resp)
    ids = np.array([e.ids[:512]], dtype=np.int64)
    m = np.array([e.attention_mask[:512]], dtype=np.int64)
    logits = sess.run(None, {"input_ids": ids, "attention_mask": m})[0][0]
    exp = [math.exp(x) for x in logits]
    ent = exp[1] / sum(exp)
    risk = 1.0 - ent
    v = "PASS" if risk < 0.70 else ("FLAG" if risk < 0.90 else "BLOCK")
    return risk, v

held_out = [json.loads(l) for l in Path("tests/golden_dataset/held_out_pairs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
adv = [json.loads(l) for l in Path("tests/golden_dataset/adversarial_pairs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

models = [
    ("FP32-ORT", CACHE / "model.onnx"),
    ("Shipped-INT8", CACHE / "model_quantized.onnx"),
    ("Gather-INT8", CACHE / "model_gather_int8.onnx"),
]

# Baseline FP32 preds
s_fp32 = ort.InferenceSession(str(CACHE / "model.onnx"), providers=["CPUExecutionProvider"])
ref_preds = [0 if run_p(s_fp32, it["context"], it["response"])[1] == "PASS" else 1 for it in held_out]

print("\n--- GATE RESULTS & RECALL TABLE ---")
print(f"{'Model':<14} | {'Held-Out Recall':<16} | {'FP32 Agree':<12} | {'Adv Acc':<10}")
print("-" * 60)
for name, pth in models:
    sess = ort.InferenceSession(str(pth), providers=["CPUExecutionProvider"])
    preds = [0 if run_p(sess, it["context"], it["response"])[1] == "PASS" else 1 for it in held_out]
    tp = sum(1 for p, it in zip(preds, held_out) if p == 1 and it["label"] == 1)
    fn = sum(1 for p, it in zip(preds, held_out) if p == 0 and it["label"] == 1)
    rec = tp / (tp + fn) * 100.0
    agree = sum(1 for a, b in zip(preds, ref_preds) if a == b) / len(held_out) * 100.0
    
    adv_corr = sum(1 for it in adv if (0 if run_p(sess, it["context"], it["response"])[1] == "PASS" else 1) == it["label"])
    adv_acc = adv_corr / len(adv) * 100.0
    print(f"{name:<14} | {rec:>6.2f}% ({tp:>3}/{tp+fn}) | {agree:>9.2f}% | {adv_acc:>6.2f}%")

print("\n--- ADVERSARIAL FLIP CASES (idx 19, 33, 61) ---")
print(f"{'Model':<14} | {'idx 19':<22} | {'idx 33':<22} | {'idx 61':<22}")
print("-" * 85)
for name, pth in models:
    sess = ort.InferenceSession(str(pth), providers=["CPUExecutionProvider"])
    r19, v19 = run_p(sess, adv[19]["context"], adv[19]["response"])
    r33, v33 = run_p(sess, adv[33]["context"], adv[33]["response"])
    r61, v61 = run_p(sess, adv[61]["context"], adv[61]["response"])
    print(f"{name:<14} | {v19:<5} (risk={r19:.4f})     | {v33:<5} (risk={r33:.4f})     | {v61:<5} (risk={r61:.4f})")

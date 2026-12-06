"""Find the exact 1 disagreement between FP32-ORT and Gather-INT8 on held-out,
evaluate adversarial, long-context, and flip cases.
"""
import json
import math
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

CACHE = Path("C:/Users/Kunal/AppData/Local/haloguard/haloguard/Cache/models/nli-deberta-v3-small")
tok = Tokenizer.from_file(str(CACHE / "tokenizer.json"))
s_fp32 = ort.InferenceSession(str(CACHE / "model.onnx"), providers=["CPUExecutionProvider"])
s_gather = ort.InferenceSession(str(CACHE / "model_gather_int8.onnx"), providers=["CPUExecutionProvider"])
s_shipped = ort.InferenceSession(str(CACHE / "model_quantized.onnx"), providers=["CPUExecutionProvider"])

def run_pair(sess, context, response):
    enc = tok.encode(context, response)
    ids = np.array([enc.ids[:512]], dtype=np.int64)
    mask = np.array([enc.attention_mask[:512]], dtype=np.int64)
    logits = sess.run(None, {"input_ids": ids, "attention_mask": mask})[0][0]
    exp = [math.exp(x) for x in logits]
    total = sum(exp)
    probs = [e / total for e in exp]
    contra, entail, neutral = probs[0], probs[1], probs[2]
    risk = 1.0 - entail
    verdict = "PASS" if risk < 0.70 else ("FLAG" if risk < 0.90 else "BLOCK")
    return risk, verdict, (entail, neutral, contra)

# 1. Held-out (300)
held_out = [json.loads(l) for l in Path("tests/golden_dataset/held_out_pairs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
print("--- HELD-OUT DISAGREEMENT CHECK ---")
disagreements = []
for i, item in enumerate(held_out):
    r_f, v_f, p_f = run_pair(s_fp32, item["context"], item["response"])
    r_g, v_g, p_g = run_pair(s_gather, item["context"], item["response"])
    pred_f = 0 if v_f == "PASS" else 1
    pred_g = 0 if v_g == "PASS" else 1
    if pred_f != pred_g or v_f != v_g:
        disagreements.append((i, item, r_f, v_f, p_f, r_g, v_g, p_g))

print(f"Found {len(disagreements)} disagreements between FP32 and Gather-INT8 on 300 held-out pairs:")
for idx, item, r_f, v_f, p_f, r_g, v_g, p_g in disagreements:
    print(f"  Index {idx}: label={item['label']} ({'Hallucination' if item['label']==1 else 'Faithful'})")
    print(f"    Context:  {item['context']}")
    print(f"    Response: {item['response']}")
    print(f"    FP32:        risk={r_f:.4f} verdict={v_f} P(ent)={p_f[0]:.4f} P(neu)={p_f[1]:.4f} P(con)={p_f[2]:.4f}")
    print(f"    Gather-INT8: risk={r_g:.4f} verdict={v_g} P(ent)={p_g[0]:.4f} P(neu)={p_g[1]:.4f} P(con)={p_g[2]:.4f}")

# 2. Adversarial (102) & Flip cases (19, 33, 61)
adv = [json.loads(l) for l in Path("tests/golden_dataset/adversarial_pairs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
print("\n--- ADVERSARIAL FLIP CASES (idx 19, 33, 61) ---")
for idx in [19, 33, 61]:
    it = adv[idx]
    r_f, v_f, _ = run_pair(s_fp32, it["context"], it["response"])
    r_s, v_s, _ = run_pair(s_shipped, it["context"], it["response"])
    r_g, v_g, _ = run_pair(s_gather, it["context"], it["response"])
    print(f"  idx {idx} (ground truth label={it['label']}):")
    print(f"    Context:  {it['context']}")
    print(f"    Response: {it['response']}")
    print(f"    FP32:        risk={r_f:.4f}  verdict={v_f}")
    print(f"    Shipped-INT8: risk={r_s:.4f}  verdict={v_s}")
    print(f"    Gather-INT8:  risk={r_g:.4f}  verdict={v_g}")

# Adversarial total accuracy
adv_f_corr = sum(1 for it in adv if (0 if run_pair(s_fp32, it['context'], it['response'])[1] == 'PASS' else 1) == it['label'])
adv_s_corr = sum(1 for it in adv if (0 if run_pair(s_shipped, it['context'], it['response'])[1] == 'PASS' else 1) == it['label'])
adv_g_corr = sum(1 for it in adv if (0 if run_pair(s_gather, it['context'], it['response'])[1] == 'PASS' else 1) == it['label'])
print("\nAdversarial accuracy (102 pairs):")
print(f"  FP32-ORT:     {adv_f_corr}/{len(adv)} ({adv_f_corr/len(adv)*100:.2f}%)")
print(f"  Shipped-INT8: {adv_s_corr}/{len(adv)} ({adv_s_corr/len(adv)*100:.2f}%)")
print(f"  Gather-INT8:  {adv_g_corr}/{len(adv)} ({adv_g_corr/len(adv)*100:.2f}%)")

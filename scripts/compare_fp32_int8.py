"""Run FP32 PyTorch reference on the adversarial eval set and compare with INT8 ONNX."""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_ID = "cross-encoder/nli-deberta-v3-small"
here = Path(__file__).parent.parent
adversarial_path = here / "tests" / "golden_dataset" / "adversarial_pairs.jsonl"
int8_results_path = here / "reports" / "adversarial_results.jsonl"

pairs = [json.loads(line) for line in adversarial_path.read_text(encoding="utf-8").splitlines() if line.strip()]
int8_results = [json.loads(line) for line in int8_results_path.read_text(encoding="utf-8").splitlines() if line.strip()]

print(f"Loading {MODEL_ID} in FP32...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
model.eval()

# Check id2label / label2id
id2label = model.config.id2label
print("id2label:", id2label)

fp32_results = []
print(f"Running inference on {len(pairs)} pairs...")

for i, p in enumerate(pairs):
    ctx = p["context"]
    resp = p["response"]
    label = p["label"]
    cat = p.get("category", "unknown")

    t0 = time.perf_counter()
    inputs = tokenizer(ctx, resp, truncation=True, max_length=512, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits[0]
        probs = torch.softmax(logits, dim=-1).numpy()
    lat = (time.perf_counter() - t0) * 1000

    # find entailment prob
    # typically id2label maps int -> 'contradiction', 'entailment', 'neutral'
    prob_dict = {id2label[idx]: float(probs[idx]) for idx in range(len(probs))}
    entailment = prob_dict.get("entailment", 0.0)
    contradiction = prob_dict.get("contradiction", 0.0)
    neutral = prob_dict.get("neutral", 0.0)
    
    risk = min(1.0, max(0.0, 1.0 - entailment))
    # Thresholds: 0.7 FLAG, 0.9 BLOCK
    if risk >= 0.9:
        verdict = "BLOCK"
    elif risk >= 0.7:
        verdict = "FLAG"
    else:
        verdict = "PASS"

    pred = 0 if verdict == "PASS" else 1

    fp32_results.append({
        "idx": i,
        "category": cat,
        "label": label,
        "pred": pred,
        "verdict": verdict,
        "score": round(risk, 4),
        "entailment": round(entailment, 4),
        "contradiction": round(contradiction, 4),
        "neutral": round(neutral, 4),
        "latency_ms": round(lat, 1)
    })
    if (i + 1) % 25 == 0:
        print(f"  ... {i+1}/{len(pairs)} done", flush=True)

# Comparison report
fp32_correct = sum(1 for r in fp32_results if r["pred"] == r["label"])
int8_correct = sum(1 for r in int8_results if r["pred"] == r["label"])
n = len(pairs)

print(f"\n{'='*60}")
print("FP32 PyTorch vs INT8 ONNX Benchmark Comparison")
print(f"{'='*60}")
print(f"FP32 Accuracy: {fp32_correct}/{n} ({fp32_correct/n:.1%})")
print(f"INT8 Accuracy: {int8_correct}/{n} ({int8_correct/n:.1%})")
print(f"Drop from quantization: {(fp32_correct - int8_correct)/n:.1%}")

# Look for score deltas and discrepancies
discrepancies = []
max_delta = 0.0
worst_pair: tuple[int, dict, dict] | None = None
sum_abs_diff = 0.0

for r_fp32, r_int8 in zip(fp32_results, int8_results, strict=False):
    idx = r_fp32["idx"]
    diff = abs(r_fp32["score"] - r_int8["score"])
    sum_abs_diff += diff
    if diff > max_delta:
        max_delta = diff
        worst_pair = (idx, r_fp32, r_int8)
    if r_fp32["verdict"] != r_int8["verdict"]:
        discrepancies.append((idx, r_fp32, r_int8))

worst_idx = worst_pair[0] if worst_pair is not None else -1
print(f"Mean absolute risk difference: {sum_abs_diff / n:.4f}")
print(f"Max absolute risk difference:  {max_delta:.4f} (idx={worst_idx})")
print(f"Verdict flips between FP32 and INT8: {len(discrepancies)}")
print("\nDiscrepancy Details:")
for idx, r_f, r_i in discrepancies:
    p = pairs[idx]
    print(f"  idx={idx:2d} cat={p['category']:<20s} label={p['label']} | FP32: {r_f['verdict']:<5s} ({r_f['score']:.3f}) vs INT8: {r_i['verdict']:<5s} ({r_i['score']:.3f})")
    print(f"     CTX: {p['context'][:70]}")
    print(f"     RSP: {p['response'][:70]}")

# Save FP32 results
out = here / "reports" / "fp32_adversarial_results.jsonl"
with out.open("w", encoding="utf-8") as f:
    for r in fp32_results:
        f.write(json.dumps(r) + "\n")
print(f"\nFP32 results saved to {out}")

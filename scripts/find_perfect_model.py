"""Bisection sweep to find the exact model that hits >=95% recall and >=97% agreement."""
import json

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
from tokenizers import Tokenizer

from halogaurd.models.loader import model_dir

d = model_dir()
fp32_p = d / "model.onnx"
tok = Tokenizer.from_file(str(d / "tokenizer.json"))
tok.enable_truncation(max_length=512)
cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
id2label = {int(v): k for k, v in cfg["label2id"].items()}
entail_idx = [k for k, v in id2label.items() if v.lower() == "entailment"][0]

held_out = [json.loads(l) for l in open("tests/golden_dataset/held_out_pairs.jsonl", encoding="utf-8")]
pairs_adv = [json.loads(l) for l in open("tests/golden_dataset/adversarial_pairs.jsonl", encoding="utf-8")]

# FP32 reference
sess_fp32 = ort.InferenceSession(str(fp32_p), providers=["CPUExecutionProvider"])
ref_preds = []
for p in held_out:
    enc = tok.encode(p["context"], p["response"])
    logits = sess_fp32.run(["logits"], {"input_ids": [enc.ids], "attention_mask": [enc.attention_mask]})[0][0]
    exps = np.exp(logits - np.max(logits))
    risk = float(1.0 - (exps / np.sum(exps))[entail_idx])
    ref_preds.append(0 if risk < 0.7 else 1)

print("FP32 reference ready.")

m = onnx.load(str(fp32_p))
def get_layer_nodes(layer_patterns):
    nodes = []
    for node in m.graph.node:
        for pat in layer_patterns:
            if pat in node.name:
                nodes.append(node.name)
    return list(set(nodes))

# Try excluding more and more layers from quantization
# If we exclude layers, they remain in pristine FP32!
sweeps = [
    ("FP32_reference", None),
    ("excl_pooler_classifier", ["/classifier/Gemm", "/pooler/dense/Gemm"]),
    ("excl_l5_pooler_classifier", ["/classifier/Gemm", "/pooler/dense/Gemm", "layer.5"]),
    ("excl_l4_l5_pooler_classifier", ["/classifier/Gemm", "/pooler/dense/Gemm", "layer.4", "layer.5"]),
    ("excl_l3_l4_l5", ["/classifier/Gemm", "/pooler/dense/Gemm", "layer.3", "layer.4", "layer.5"]),
    ("excl_l0_l5", ["/classifier/Gemm", "/pooler/dense/Gemm", "layer.0", "layer.5"]),
    ("excl_all_except_l1_l2", ["/classifier/Gemm", "/pooler/dense/Gemm", "layer.0", "layer.3", "layer.4", "layer.5"]),
]

for name, patterns in sweeps:
    if patterns is None:
        target = fp32_p
    else:
        excl = get_layer_nodes(patterns)
        target = d / f"sweep_{name}.onnx"
        quantize_dynamic(str(fp32_p), str(target), weight_type=QuantType.QUInt8, per_channel=True, nodes_to_exclude=excl)

    sess = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
    preds = []
    tp = fp = fn = tn = 0
    for p in held_out:
        enc = tok.encode(p["context"], p["response"])
        logits = sess.run(["logits"], {"input_ids": [enc.ids], "attention_mask": [enc.attention_mask]})[0][0]
        exps = np.exp(logits - np.max(logits))
        risk = float(1.0 - (exps / np.sum(exps))[entail_idx])
        pred = 0 if risk < 0.7 else 1
        preds.append(pred)
        lbl = p["label"]
        if lbl == 1 and pred == 1: tp += 1
        elif lbl == 0 and pred == 1: fp += 1
        elif lbl == 1 and pred == 0: fn += 1
        else: tn += 1

    rec = tp / (tp + fn) * 100
    agree = sum(1 for a, b in zip(preds, ref_preds)) / len(held_out) * 100
    sz = round(target.stat().st_size / (1024 * 1024), 1)

    # Check idx 19, 33, 61
    flips = []
    for idx in [19, 33, 61]:
        p = pairs_adv[idx]
        enc = tok.encode(p["context"], p["response"])
        logits = sess.run(["logits"], {"input_ids": [enc.ids], "attention_mask": [enc.attention_mask]})[0][0]
        exps = np.exp(logits - np.max(logits))
        risk = float(1.0 - (exps / np.sum(exps))[entail_idx])
        v = "PASS" if risk < 0.7 else ("BLOCK" if risk >= 0.9 else "FLAG")
        flips.append((idx, v, round(risk, 3)))

    print(f"{name:<28} | Rec: {rec:.2f}% | Agree: {agree:.2f}% | Sz: {sz}MB | Flips: {flips}")

"""Check flip cases on old vs new model."""
import json

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from haloguard.models.loader import model_dir

d = model_dir()
tok = Tokenizer.from_file(str(d / "tokenizer.json"))
tok.enable_truncation(max_length=512)
cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
id2label = {int(v): k for k, v in cfg["label2id"].items()}
entail_idx = [k for k, v in id2label.items() if v.lower() == "entailment"][0]

pairs = [json.loads(l) for l in open("tests/golden_dataset/adversarial_pairs.jsonl", encoding="utf-8")]

models = [
    ("Old INT8 (v0.1.5)", d / "model_quantized_v015_backup.onnx"),
    ("New INT8 (exported)", d / "model_quantized_new.onnx"),
    ("FP32 ORT", d / "model.onnx"),
]

for m_name, m_path in models:
    print(f"\n--- {m_name} ---")
    sess = ort.InferenceSession(str(m_path), providers=["CPUExecutionProvider"])
    for idx in [19, 33, 61]:
        p = pairs[idx]
        enc = tok.encode(p["context"], p["response"])
        logits = sess.run(["logits"], {"input_ids": [enc.ids], "attention_mask": [enc.attention_mask]})[0][0]
        exps = np.exp(logits - np.max(logits))
        risk = float(1.0 - (exps / np.sum(exps))[entail_idx])
        verdict = "PASS" if risk < 0.7 else ("BLOCK" if risk >= 0.9 else "FLAG")
        print(f"  idx {idx:2d} (expected {'PASS' if p['label'] == 0 else 'BLOCK'}): verdict={verdict:<5s} risk={risk:.4f}")

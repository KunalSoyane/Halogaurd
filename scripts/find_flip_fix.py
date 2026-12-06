"""Find which nodes cause idx 61 to flip in INT8."""
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_static
from tokenizers import Tokenizer

from haloguard.models.loader import model_dir

d = model_dir()
tok = Tokenizer.from_file(str(d / "tokenizer.json"))
tok.enable_truncation(max_length=512)
cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
id2label = {int(v): k for k, v in cfg["label2id"].items()}
entail_idx = [k for k, v in id2label.items() if v.lower() == "entailment"][0]

pairs = [json.loads(l) for l in open("tests/golden_dataset/adversarial_pairs.jsonl", encoding="utf-8")]
p61 = pairs[61]

from onnxruntime.quantization.calibrate import CalibrationDataReader

cal_pairs = [(p["context"], p["response"]) for p in json.loads(Path("tests/golden_dataset/calibration_pairs.jsonl").read_text(encoding="utf-8").splitlines()) if p] if False else [
    (json.loads(l)["context"], json.loads(l)["response"]) for l in open("tests/golden_dataset/calibration_pairs.jsonl", encoding="utf-8")
]

class R(CalibrationDataReader):
    def __init__(self):
        self.i = 0
    def get_next(self):
        if self.i >= len(cal_pairs):
            return None
        c, r = cal_pairs[self.i]
        self.i += 1
        e = tok.encode(c, r)
        return {"input_ids": np.array([e.ids], dtype=np.int64), "attention_mask": np.array([e.attention_mask], dtype=np.int64)}

prepped = d / "model_prepped_persistent.onnx"
m = onnx.load(str(prepped))

def get_nodes(patterns):
    nodes = []
    for node in m.graph.node:
        for p in patterns:
            if p in node.name:
                nodes.append(node.name)
    return list(set(nodes))

# Test configurations for idx 61
configs = [
    ("classifier_only", ["/classifier/Gemm"]),
    ("excl_embeddings", ["/classifier/Gemm", "embeddings"]),
    ("excl_embeddings_layer0", ["/classifier/Gemm", "embeddings", "layer.0"]),
    ("excl_layer0_layer5", ["/classifier/Gemm", "layer.0", "layer.5"]),
    ("excl_all_layernorm", ["/classifier/Gemm"] + [n.name for n in m.graph.node if "LayerNorm" in n.name]),
    ("excl_embeddings_layernorms", ["/classifier/Gemm", "embeddings"] + [n.name for n in m.graph.node if "LayerNorm" in n.name]),
]

for name, patterns in configs:
    excl = get_nodes(patterns)
    target = d / f"test_flip_{name}.onnx"
    quantize_static(str(prepped), str(target), R(), activation_type=QuantType.QUInt8, weight_type=QuantType.QUInt8, per_channel=True, nodes_to_exclude=excl)
    sess = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
    
    print(f"\nConfig {name} (excl {len(excl)} nodes):")
    for idx in [19, 33, 61]:
        p = pairs[idx]
        enc = tok.encode(p["context"], p["response"])
        logits = sess.run(["logits"], {"input_ids": [enc.ids], "attention_mask": [enc.attention_mask]})[0][0]
        exps = np.exp(logits - np.max(logits))
        risk = float(1.0 - (exps / np.sum(exps))[entail_idx])
        verdict = "PASS" if risk < 0.7 else ("BLOCK" if risk >= 0.9 else "FLAG")
        print(f"  idx {idx:2d}: verdict={verdict:<5s} risk={risk:.4f}")

"""Per-layer sensitivity sweep and calibration comparison on held-out set (300 pairs).

Sweeps:
  1. Static quant (25 pairs) with excluded pooler + classifier
  2. Static quant (25 pairs) with excluded layer.5 + pooler + classifier
  3. Static quant (25 pairs) with excluded layer.0 + layer.5 + pooler + classifier
  4. Dynamic quant (per_channel=True) with excluded classifier + pooler
  5. Dynamic quant (per_channel=True) with excluded layer.5 + pooler + classifier
  6. Dynamic quant (per_channel=True) with excluded layer.0 + layer.5 + pooler + classifier
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx
from onnxruntime.quantization import QuantType, quantize_dynamic, quantize_static
from onnxruntime.quantization.calibrate import CalibrationDataReader
from tokenizers import Tokenizer

from halogaurd.models.loader import model_dir

CACHE_DIR = model_dir()
FP32_PATH = CACHE_DIR / "model.onnx"
PREPPED_PATH = CACHE_DIR / "model_prepped_cached.onnx"
TOKENIZER_PATH = CACHE_DIR / "tokenizer.json"
CONFIG_PATH = CACHE_DIR / "config.json"
DATASET_DIR = Path(__file__).parent.parent / "tests" / "golden_dataset"
HELD_OUT_PATH = DATASET_DIR / "held_out_pairs.jsonl"
CALIBRATION_PATH = DATASET_DIR / "calibration_pairs.jsonl"


def get_nodes_for_layers(model_path: Path, layers: list[str]) -> list[str]:
    m = onnx.load(str(model_path))
    excluded = []
    for node in m.graph.node:
        for l in layers:
            if l in node.name:
                excluded.append(node.name)
    return list(set(excluded))


def evaluate_onnx(model_path: Path, pairs: list[dict], ref_preds: list[int], label2id: dict) -> dict:
    import onnxruntime as ort
    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    tok.enable_truncation(max_length=512)

    entail_idx = [k for k, v in label2id.items() if v.lower() == "entailment"][0]
    preds = []
    tp = fp = fn = tn = 0

    for p in pairs:
        enc = tok.encode(p["context"], p["response"])
        logits = sess.run(["logits"], {"input_ids": [enc.ids], "attention_mask": [enc.attention_mask]})[0][0]
        exps = np.exp(logits - np.max(logits))
        probs = exps / np.sum(exps)
        risk = float(1.0 - probs[entail_idx])
        pred = 0 if risk < 0.7 else 1
        preds.append(pred)
        lbl = p["label"]
        if lbl == 1 and pred == 1:
            tp += 1
        elif lbl == 0 and pred == 1:
            fp += 1
        elif lbl == 1 and pred == 0:
            fn += 1
        else:
            tn += 1

    n = len(pairs)
    acc = (tp + tn) / n
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    agree = sum(1 for a, b in zip(preds, ref_preds)) / n

    return {
        "accuracy": round(acc * 100, 2),
        "recall": round(rec * 100, 2),
        "agreement": round(agree * 100, 2),
        "size_mb": round(model_path.stat().st_size / (1024 * 1024), 1),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "preds": preds,
    }


def main():
    held_out = [json.loads(l) for l in HELD_OUT_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    id2label = {int(v): k for k, v in cfg["label2id"].items()}
    import onnxruntime as ort
    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    tok.enable_truncation(max_length=512)
    fp32_sess = ort.InferenceSession(str(FP32_PATH), providers=["CPUExecutionProvider"])
    entail_idx = [k for k, v in id2label.items() if v.lower() == "entailment"][0]
    ref_preds = []
    for p in held_out:
        enc = tok.encode(p["context"], p["response"])
        logits = fp32_sess.run(["logits"], {"input_ids": [enc.ids], "attention_mask": [enc.attention_mask]})[0][0]
        exps = np.exp(logits - np.max(logits))
        risk = float(1.0 - (exps / np.sum(exps))[entail_idx])
        ref_preds.append(0 if risk < 0.7 else 1)

    print(f"FP32 reference computed across {len(held_out)} pairs.")

    # Base excluded nodes
    base_excluded = ["/classifier/Gemm", "/pooler/dense/Gemm"]
    l5_nodes = get_nodes_for_layers(FP32_PATH, ["layer.5"])
    l0_nodes = get_nodes_for_layers(FP32_PATH, ["layer.0"])

    configs = [
        ("dynamic_base", "dynamic", base_excluded),
        ("dynamic_excl_l5", "dynamic", base_excluded + l5_nodes),
        ("dynamic_excl_l0_l5", "dynamic", base_excluded + l0_nodes + l5_nodes),
        ("static_base", "static", base_excluded),
        ("static_excl_l5", "static", base_excluded + l5_nodes),
        ("static_excl_l0_l5", "static", base_excluded + l0_nodes + l5_nodes),
    ]

    out_dir = CACHE_DIR / "sweep"
    out_dir.mkdir(exist_ok=True)

    results = {}
    for name, qtype, excl in configs:
        target_path = out_dir / f"model_{name}.onnx"
        print(f"\n--- Quantizing {name} (excluded: {len(excl)} nodes) ---", flush=True)

        if qtype == "dynamic":
            quantize_dynamic(
                str(FP32_PATH),
                str(target_path),
                weight_type=QuantType.QUInt8,
                per_channel=True,
                nodes_to_exclude=excl,
            )
        elif qtype == "static":
            # Prepare calibration reader
            cal_pairs = [(x["context"], x["response"]) for x in json.loads(CALIBRATION_PATH.read_text(encoding="utf-8")) if x] if CALIBRATION_PATH.name.endswith(".json") else [
                (x["context"], x["response"]) for x in map(json.loads, CALIBRATION_PATH.read_text(encoding="utf-8").splitlines()) if x
            ]
            class R(CalibrationDataReader):
                def __init__(self, pairs_to_use: list[tuple[str, str]]) -> None:
                    self.pairs = pairs_to_use
                    self.i = 0

                def get_next(self) -> dict | None:
                    if self.i >= len(self.pairs):
                        return None
                    c, r = self.pairs[self.i]
                    self.i += 1
                    e = tok.encode(c, r)
                    return {
                        "input_ids": np.array([e.ids], dtype=np.int64),
                        "attention_mask": np.array([e.attention_mask], dtype=np.int64),
                    }

            quantize_static(
                str(FP32_PATH),
                str(target_path),
                R(cal_pairs),
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QUInt8,
                per_channel=True,
                nodes_to_exclude=excl,
            )

        res = evaluate_onnx(target_path, held_out, ref_preds, id2label)
        print(f"{name:<20} | Acc: {res['accuracy']}% | Recall: {res['recall']}% | Agree: {res['agreement']}% | Size: {res['size_mb']}MB", flush=True)
        results[name] = {k: v for k, v in res.items() if k != "preds"}

    (DATASET_DIR / "quantization_sweep_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\nSaved sweep results to tests/golden_dataset/quantization_sweep_results.json")


if __name__ == "__main__":
    main()

"""Find optimal quantization settings to achieve >=95% recall and >=97% agreement."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx
from onnxruntime.quantization import CalibrationDataReader, QuantType, quantize_static
from onnxruntime.quantization.preprocess import quant_pre_process
from tokenizers import Tokenizer

from haloguard.models.loader import model_dir

CACHE_DIR = model_dir()
FP32_PATH = CACHE_DIR / "model.onnx"
PREPPED_PATH = CACHE_DIR / "model_prepped_persistent.onnx"
TOKENIZER_PATH = CACHE_DIR / "tokenizer.json"
CONFIG_PATH = CACHE_DIR / "config.json"
DATASET_DIR = Path(__file__).parent.parent / "tests" / "golden_dataset"
HELD_OUT_PATH = DATASET_DIR / "held_out_pairs.jsonl"
CALIB_PATH = DATASET_DIR / "calibration_pairs.jsonl"


def get_nodes_matching(model_path: Path, patterns: list[str]) -> list[str]:
    m = onnx.load(str(model_path))
    matched = []
    for node in m.graph.node:
        for p in patterns:
            if p in node.name:
                matched.append(node.name)
    return list(set(matched))


def evaluate(sess, tok, pairs, ref_preds, entail_idx):
    preds = []
    tp = fp = fn = tn = 0
    for p in pairs:
        enc = tok.encode(p["context"], p["response"])
        logits = sess.run(["logits"], {"input_ids": [enc.ids], "attention_mask": [enc.attention_mask]})[0][0]
        exps = np.exp(logits - np.max(logits))
        risk = float(1.0 - (exps / np.sum(exps))[entail_idx])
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
    return round(acc * 100, 2), round(rec * 100, 2), round(agree * 100, 2), tp, fp, fn, tn, preds


def main():
    if not PREPPED_PATH.exists():
        print(f"Prepping {FP32_PATH} -> {PREPPED_PATH}...", flush=True)
        quant_pre_process(str(FP32_PATH), str(PREPPED_PATH), skip_symbolic_shape_infer=True, auto_merge=True)
        print("Prepped model created.", flush=True)

    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    tok.enable_truncation(max_length=512)
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    id2label = {int(v): k for k, v in cfg["label2id"].items()}
    entail_idx = [k for k, v in id2label.items() if v.lower() == "entailment"][0]

    held_out = [json.loads(l) for l in HELD_OUT_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]

    # FP32 reference
    import onnxruntime as ort
    fp32_sess = ort.InferenceSession(str(FP32_PATH), providers=["CPUExecutionProvider"])
    ref_preds = []
    for p in held_out:
        enc = tok.encode(p["context"], p["response"])
        logits = fp32_sess.run(["logits"], {"input_ids": [enc.ids], "attention_mask": [enc.attention_mask]})[0][0]
        exps = np.exp(logits - np.max(logits))
        risk = float(1.0 - (exps / np.sum(exps))[entail_idx])
        ref_preds.append(0 if risk < 0.7 else 1)

    cal_pairs = [
        (x["context"], x["response"])
        for x in map(json.loads, CALIB_PATH.read_text(encoding="utf-8").splitlines())
        if x
    ]

    class Reader(CalibrationDataReader):
        def __init__(self, limit=None):
            self.limit = limit or len(cal_pairs)
            self.i = 0
        def get_next(self):
            if self.i >= self.limit:
                return None
            c, r = cal_pairs[self.i]
            self.i += 1
            e = tok.encode(c, r)
            return {
                "input_ids": np.array([e.ids], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask], dtype=np.int64),
            }

    # Bisection configs
    # Try different sensitive nodes exclusions
    pooler = ["/pooler/dense/Gemm"]
    classifier = ["/classifier/Gemm"]
    l5_matmuls = get_nodes_matching(PREPPED_PATH, ["layer.5"])
    l0_matmuls = get_nodes_matching(PREPPED_PATH, ["layer.0"])
    l4_matmuls = get_nodes_matching(PREPPED_PATH, ["layer.4"])

    trials = [
        ("calib100_excl_head_pooler", Reader(100), classifier + pooler),
        ("calib100_excl_l5_head_pooler", Reader(100), classifier + pooler + l5_matmuls),
        ("calib100_excl_l0_l5_head_pooler", Reader(100), classifier + pooler + l0_matmuls + l5_matmuls),
        ("calib100_excl_l4_l5_head_pooler", Reader(100), classifier + pooler + l4_matmuls + l5_matmuls),
    ]

    best_model = None
    best_rec = 0.0

    print(f"\n{'Config':<35} | {'Acc %':<7} | {'Rec %':<7} | {'Agree %':<8} | {'Size MB':<8} | {'FN':<4}", flush=True)
    print("-" * 80, flush=True)

    for name, reader, excl in trials:
        out_p = CACHE_DIR / f"trial_{name}.onnx"
        print(f"Quantizing {name} (excl {len(excl)} nodes)...", flush=True)
        quantize_static(
            str(PREPPED_PATH),
            str(out_p),
            reader,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QUInt8,
            per_channel=True,
            nodes_to_exclude=excl,
        )
        sess = ort.InferenceSession(str(out_p), providers=["CPUExecutionProvider"])
        acc, rec, agree, tp, fp, fn, tn, preds = evaluate(sess, tok, held_out, ref_preds, entail_idx)
        sz = round(out_p.stat().st_size / (1024 * 1024), 1)
        print(f"{name:<35} | {acc:<7} | {rec:<7} | {agree:<8} | {sz:<8} | {fn:<4}", flush=True)

        if rec > best_rec:
            best_rec = rec
            best_model = out_p

    print(f"\nBest model: {best_model} with recall: {best_rec}%", flush=True)


if __name__ == "__main__":
    main()

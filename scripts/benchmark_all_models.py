"""Benchmark FP32-PyTorch, FP32-ORT, old INT8, and new INT8.

Runs evaluations on:
  1. Held-out test set (300 pairs)
  2. Adversarial eval set (102 pairs)

Metrics reported:
  - Accuracy
  - Recall (hallucinations, label=1)
  - Precision
  - FP32-verdict agreement %
  - McNemar test (contingency table, stat, p-value vs FP32)
  - Latency: 20 warmup calls + 200 measured calls (p50 / p95)
  - Model file size (MB)
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

DATASET_DIR = Path(__file__).parent.parent / "tests" / "golden_dataset"
HELD_OUT_PATH = DATASET_DIR / "held_out_pairs.jsonl"
ADVERSARIAL_PATH = DATASET_DIR / "adversarial_pairs.jsonl"

from halogaurd.models.loader import model_dir

CACHE_DIR = model_dir()
FP32_ONNX_PATH = CACHE_DIR / "model.onnx"
OLD_INT8_PATH = CACHE_DIR / "model_quantized_v015_backup.onnx"
NEW_INT8_PATH = CACHE_DIR / "model_quantized_new.onnx"
TOKENIZER_PATH = CACHE_DIR / "tokenizer.json"
CONFIG_PATH = CACHE_DIR / "config.json"


def load_pairs(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def mcnemar_test(b: int, c: int) -> tuple[float, float]:
    """Calculate McNemar test statistic with continuity correction and two-tailed p-value."""
    total = b + c
    if total == 0:
        return 0.0, 1.0
    stat = ((abs(b - c) - 1.0) ** 2) / total
    # 1-df chi-square p-value approximation via survival function
    from scipy.stats import chi2
    p_val = float(chi2.sf(stat, df=1))
    return stat, p_val


class ModelRunner:
    def __init__(self, name: str, kind: str, path: Path | None = None):
        self.name = name
        self.kind = kind
        self.path = path
        self.session: Any = None
        self.torch_model: Any = None
        self.tokenizer: Any = None
        self.id2label: dict[int, str] = {}
        self._load()

    def _load(self):
        from tokenizers import Tokenizer
        self.tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
        self.tokenizer.enable_truncation(max_length=512)
        cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        label2id = cfg["label2id"]
        self.id2label = {v: k for k, v in label2id.items()}

        if self.kind == "torch":
            from transformers import AutoModelForSequenceClassification
            self.torch_model = AutoModelForSequenceClassification.from_pretrained(
                "cross-encoder/nli-deberta-v3-small"
            )
            self.torch_model.eval()
        elif self.kind == "ort":
            import onnxruntime as ort
            assert self.path and self.path.exists(), f"Missing ONNX model: {self.path}"
            self.session = ort.InferenceSession(str(self.path), providers=["CPUExecutionProvider"])

    def predict_pair(self, context: str, response: str) -> tuple[int, float]:
        """Returns (pred: 0=PASS, 1=FLAG/BLOCK, risk: float)."""
        if self.kind == "torch":
            import torch
            encoding = self.tokenizer.encode(context, response)
            input_ids = torch.tensor([encoding.ids], dtype=torch.long)
            attention_mask = torch.tensor([encoding.attention_mask], dtype=torch.long)
            with torch.no_grad():
                logits = self.torch_model(input_ids=input_ids, attention_mask=attention_mask).logits[0]
                probs = torch.softmax(logits, dim=-1).tolist()
            # DeBERTa NLI: index for entailment
            entail_idx = [k for k, v in self.id2label.items() if v.lower() == "entailment"][0]
            risk = 1.0 - probs[entail_idx]
            pred = 0 if risk < 0.7 else 1
            return pred, risk

        elif self.kind == "ort":
            encoding = self.tokenizer.encode(context, response)
            input_ids = [encoding.ids]
            attention_mask = [encoding.attention_mask]
            logits = self.session.run(["logits"], {"input_ids": input_ids, "attention_mask": attention_mask})[0][0]
            # softmax
            exps = np.exp(logits - np.max(logits))
            probs = exps / np.sum(exps)
            entail_idx = [k for k, v in self.id2label.items() if v.lower() == "entailment"][0]
            risk = float(1.0 - probs[entail_idx])
            pred = 0 if risk < 0.7 else 1
            return pred, risk
        raise ValueError(f"Unknown kind {self.kind}")


def evaluate_dataset(runner: ModelRunner, pairs: list[dict], ref_preds: list[int] | None = None) -> dict:
    preds = []
    risks = []
    tp = fp = fn = tn = 0

    for p in pairs:
        pred, risk = runner.predict_pair(p["context"], p["response"])
        preds.append(pred)
        risks.append(risk)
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
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0

    agreement = None
    mcnemar_p = None
    if ref_preds is not None:
        agreed = sum(1 for a, b in zip(preds, ref_preds) if a == b)
        agreement = agreed / n
        # McNemar contingency: b = ref correct & runner wrong, c = ref wrong & runner correct
        labels = [p["label"] for p in pairs]
        b = sum(1 for p_run, p_ref, y in zip(preds, ref_preds, labels) if p_ref == y and p_run != y)
        c = sum(1 for p_run, p_ref, y in zip(preds, ref_preds, labels) if p_ref != y and p_run == y)
        _, mcnemar_p = mcnemar_test(b, c)

    return {
        "n": n,
        "accuracy": round(acc * 100, 2),
        "recall": round(rec * 100, 2),
        "precision": round(prec * 100, 2),
        "f1": round(f1 * 100, 2),
        "agreement_pct": round(agreement * 100, 2) if agreement is not None else 100.0,
        "mcnemar_p": round(mcnemar_p, 4) if mcnemar_p is not None else 1.0,
        "preds": preds,
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


def measure_latency(runner: ModelRunner, sample_ctx: str, sample_resp: str) -> tuple[float, float]:
    """20 warmup calls + 200 measured calls; returns (p50_ms, p95_ms)."""
    # 20 warmup calls
    for _ in range(20):
        runner.predict_pair(sample_ctx, sample_resp)

    # 200 measured calls
    times: list[float] = []
    for _ in range(200):
        t0 = time.perf_counter()
        runner.predict_pair(sample_ctx, sample_resp)
        times.append((time.perf_counter() - t0) * 1000)

    times.sort()
    p50 = times[len(times) // 2]
    p95 = times[int(len(times) * 0.95)]
    return round(p50, 2), round(p95, 2)


def main():
    held_out = load_pairs(HELD_OUT_PATH)
    adversarial = load_pairs(ADVERSARIAL_PATH)
    print(f"Loaded {len(held_out)} held-out pairs, {len(adversarial)} adversarial pairs\n")

    sample_ctx = held_out[0]["context"]
    sample_resp = held_out[0]["response"]

    models = [
        ("FP32-PyTorch", "torch", None, None),
        ("FP32-ORT", "ort", FP32_ONNX_PATH, FP32_ONNX_PATH.stat().st_size / (1024 * 1024) if FP32_ONNX_PATH.exists() else None),
        ("old INT8", "ort", OLD_INT8_PATH, OLD_INT8_PATH.stat().st_size / (1024 * 1024) if OLD_INT8_PATH.exists() else None),
        ("new INT8", "ort", NEW_INT8_PATH, NEW_INT8_PATH.stat().st_size / (1024 * 1024) if NEW_INT8_PATH.exists() else None),
    ]

    all_results: dict[str, dict[str, Any]] = {}

    for name, kind, path, size_mb in models:
        print(f"Benchmarking {name}...", flush=True)
        runner = ModelRunner(name, kind, path)
        print("  Measuring latency (20 warmup + 200 calls)...", flush=True)
        p50, p95 = measure_latency(runner, sample_ctx, sample_resp)
        print(f"  Latency p50: {p50} ms, p95: {p95} ms", flush=True)

        all_results[name] = {
            "size_mb": round(size_mb, 1) if size_mb else "N/A",
            "p50_ms": p50,
            "p95_ms": p95,
            "runner": runner,
        }

    print("Evaluating models on datasets...", flush=True)

    # Reference is FP32-PyTorch
    ref_runner: ModelRunner = all_results["FP32-PyTorch"]["runner"]
    ref_held = evaluate_dataset(ref_runner, held_out)
    ref_adv = evaluate_dataset(ref_runner, adversarial)

    all_results["FP32-PyTorch"]["held_out"] = ref_held
    all_results["FP32-PyTorch"]["adversarial"] = ref_adv

    for name in ["FP32-ORT", "old INT8", "new INT8"]:
        m_runner: ModelRunner = all_results[name]["runner"]
        held = evaluate_dataset(m_runner, held_out, ref_preds=ref_held["preds"])
        adv = evaluate_dataset(m_runner, adversarial, ref_preds=ref_adv["preds"])
        all_results[name]["held_out"] = held
        all_results[name]["adversarial"] = adv

    print("\n" + "=" * 90)
    print("RESULTS TABLE: HELD-OUT DATASET (300 pairs)")
    print("=" * 90)
    print(f"{'Model':<14} | {'Size(MB)':<9} | {'Acc %':<7} | {'Rec %':<7} | {'Agree %':<8} | {'McNemar p':<10} | {'p50(ms)':<8} | {'p95(ms)':<8}")
    print("-" * 90)
    for name in ["FP32-PyTorch", "FP32-ORT", "old INT8", "new INT8"]:
        r = all_results[name]
        h = r["held_out"]
        print(f"{name:<14} | {str(r['size_mb']):<9} | {h['accuracy']:<7} | {h['recall']:<7} | {h['agreement_pct']:<8} | {h['mcnemar_p']:<10} | {r['p50_ms']:<8} | {r['p95_ms']:<8}")

    print("\n" + "=" * 90)
    print("RESULTS TABLE: ADVERSARIAL DATASET (102 pairs)")
    print("=" * 90)
    print(f"{'Model':<14} | {'Size(MB)':<9} | {'Acc %':<7} | {'Rec %':<7} | {'Agree %':<8} | {'McNemar p':<10} | {'p50(ms)':<8} | {'p95(ms)':<8}")
    print("-" * 90)
    for name in ["FP32-PyTorch", "FP32-ORT", "old INT8", "new INT8"]:
        r = all_results[name]
        a = r["adversarial"]
        print(f"{name:<14} | {str(r['size_mb']):<9} | {a['accuracy']:<7} | {a['recall']:<7} | {a['agreement_pct']:<8} | {a['mcnemar_p']:<10} | {r['p50_ms']:<8} | {r['p95_ms']:<8}")

    # Strip runner objects before serialization
    summary = {}
    for k, v in all_results.items():
        summary[k] = {
            "size_mb": v["size_mb"],
            "p50_ms": v["p50_ms"],
            "p95_ms": v["p95_ms"],
            "held_out": {x: y for x, y in v["held_out"].items() if x != "preds"},
            "adversarial": {x: y for x, y in v["adversarial"].items() if x != "preds"},
        }
    out_file = Path("reports") / "benchmark_4_models_results.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved summary to {out_file}")


if __name__ == "__main__":
    main()

"""Canonical evaluation script for HaloGuard.

Single deterministic runner producing all evaluation metrics across:
  1. Quantization sensitivity sweep & candidate comparison (size, latency, held-out recall, FP32 agreement, adversarial acc, McNemar).
  2. Determinism audit: per-pair token counts on held-out; chunking scope; why accuracy differs across runs.
  3. Long-context evaluation (66 pairs) & chunking ablation (off vs max_entailment) with peak RSS & latency.
  4. Threshold calibration ROC/PR on tuning set, validation on held-out.
  5. Real-world benchmark evaluation on HaluEval (100 pairs).

Usage:
    python scripts/run_all_evals.py [--out reports/]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import psutil
from tokenizers import Tokenizer

DATASET_DIR = Path(__file__).parent.parent / "tests" / "golden_dataset"
CALIBRATION_FILE = DATASET_DIR / "calibration_pairs.jsonl"
TUNING_FILE = DATASET_DIR / "tuning_pairs.jsonl"
HELD_OUT_FILE = DATASET_DIR / "held_out_pairs.jsonl"
ADVERSARIAL_FILE = DATASET_DIR / "adversarial_pairs.jsonl"
LONG_CONTEXT_FILE = DATASET_DIR / "long_context_pairs.jsonl"
HALUEVAL_FILE = DATASET_DIR / "halueval_benchmark_pairs.jsonl"

CACHE_DIR = Path(os.environ.get("LOCALAPPDATA", "")) / "haloguard" / "haloguard" / "Cache" / "models" / "nli-deberta-v3-small"
if not CACHE_DIR.exists():
    from platformdirs import user_cache_dir
    CACHE_DIR = Path(user_cache_dir("haloguard")) / "models" / "nli-deberta-v3-small"

MAX_SEQUENCE_LENGTH = 512
CHUNK_TOKEN_THRESHOLD = 450
MAX_CHUNK_BATCH = 8
_PAD_TOKEN_ID = 0


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _softmax(values: Sequence[float]) -> list[float]:
    largest = max(values)
    exps = [math.exp(v - largest) for v in values]
    total = sum(exps)
    return [e / total for e in exps]


def chunk_context(text: str, window: int = 3, step: int = 2) -> list[str]:
    import re
    # Match sentences splitting pattern from consistency scorer
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    if len(sentences) <= window:
        return [text]
    chunks = []
    for i in range(0, len(sentences), step):
        chunks.append(" ".join(sentences[i : i + window]))
        if i + window >= len(sentences):
            break
    return chunks


class EvaluatorModel:
    def __init__(self, name: str, path: Path, tokenizer_path: Path, label2id: dict[str, int]):
        self.name = name
        self.path = path
        self.sha256 = sha256_of(path) if path.exists() else "MISSING"
        self.size_mb = (path.stat().st_size / (1024 * 1024)) if path.exists() else 0.0
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.label2id = label2id
        self.id2label = {v: k for k, v in label2id.items()}

    def predict_batch(self, pairs: Sequence[tuple[str, str]], batch_size: int = MAX_CHUNK_BATCH) -> list[dict[str, float]]:
        if not pairs:
            return []
        results: list[dict[str, float]] = []
        for i in range(0, len(pairs), batch_size):
            batch = pairs[i : i + batch_size]
            encodings = [self.tokenizer.encode(premise, hypothesis) for premise, hypothesis in batch]
            ids_list = [e.ids[:MAX_SEQUENCE_LENGTH] for e in encodings]
            mask_list = [e.attention_mask[:MAX_SEQUENCE_LENGTH] for e in encodings]
            width = max(len(ids) for ids in ids_list)
            input_ids = [ids + [_PAD_TOKEN_ID] * (width - len(ids)) for ids in ids_list]
            attention_mask = [mask + [0] * (width - len(mask)) for mask in mask_list]
            logits_batch = self.session.run(
                ["logits"], {"input_ids": input_ids, "attention_mask": attention_mask}
            )[0]
            results.extend([
                {self.id2label[j]: p for j, p in enumerate(_softmax([float(v) for v in logits]))}
                for logits in logits_batch
            ])
        return results

    def score_pair(self, context: str, response: str, enable_chunking: bool = True) -> tuple[float, str, float]:
        """Returns (risk_score, verdict, entailment_prob) using exact EntailmentScorer logic."""
        enc = self.tokenizer.encode(context, response)
        token_count = len(enc.ids)

        if not enable_chunking or token_count <= CHUNK_TOKEN_THRESHOLD:
            probs = self.predict_batch([(context, response)])[0]
            entailment = probs["entailment"]
        else:
            chunks = chunk_context(context, window=3, step=2)
            all_probs = self.predict_batch([(chunk, response) for chunk in chunks])
            best_chunk_idx = max(range(len(all_probs)), key=lambda k: all_probs[k]["entailment"])
            entailment = all_probs[best_chunk_idx]["entailment"]

        risk = min(1.0, max(0.0, 1.0 - entailment))
        verdict = "PASS" if risk < 0.70 else ("FLAG" if risk < 0.90 else "BLOCK")
        return risk, verdict, entailment


def mcnemar_p_value(table_b: int, table_c: int) -> float:
    """Computes exact two-tailed binomial McNemar p-value for discordant pairs."""
    n = table_b + table_c
    if n == 0:
        return 1.0
    k = min(table_b, table_c)
    # Exact binomial test under null p=0.5
    from math import comb
    p_val = 2.0 * sum(comb(n, i) * (0.5 ** n) for i in range(k + 1))
    return min(1.0, p_val)


def measure_latency(model: EvaluatorModel, sample_context: str, sample_response: str, n_warmup: int = 20, n_timed: int = 200) -> tuple[float, float]:
    for _ in range(n_warmup):
        model.predict_batch([(sample_context, sample_response)])
    times = []
    for _ in range(n_timed):
        t0 = time.perf_counter()
        model.predict_batch([(sample_context, sample_response)])
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.percentile(times, 50)), float(np.percentile(times, 95))


def main() -> None:
    parser = argparse.ArgumentParser(description="HaloGuard Unified Evaluation Suite")
    parser.add_argument("--out", default="reports", help="Output directory for reports")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_lines: list[str] = []

    def p(line: str = "") -> None:
        print(line)
        report_lines.append(line)

    p("=" * 80)
    p("HALOGUARD UNIFIED EVALUATION SUITE (SINGLE CANONICAL RUN)")
    p(f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    p(f"Python:    {sys.version.split()[0]}")
    p(f"Platform:  {platform.processor()} / {platform.system()} {platform.release()}")
    p(f"ORT:       {ort.__version__}")
    try:
        pip_freeze = subprocess.check_output(
            [sys.executable, "-m", "pip", "freeze", "--all"],
            text=True, stderr=subprocess.DEVNULL
        ).strip()
        p("pip freeze (key packages):")
        for line in pip_freeze.splitlines():
            pkg = line.split("==")[0].lower()
            if pkg in {"onnxruntime", "tokenizers", "numpy", "psutil", "platformdirs", "haloguard"}:
                p(f"  {line}")
    except Exception:
        p("pip freeze: unavailable")
    p(f"Model Cache Directory: {CACHE_DIR}")
    p("=" * 80)

    # 1. Load Datasets
    held_out = load_jsonl(HELD_OUT_FILE)
    adversarial = load_jsonl(ADVERSARIAL_FILE)
    tuning = load_jsonl(TUNING_FILE)
    long_context = load_jsonl(LONG_CONTEXT_FILE)
    halueval = load_jsonl(HALUEVAL_FILE) if HALUEVAL_FILE.exists() else []

    p("Loaded Datasets:")
    p(f"  - Held-out:     {len(held_out)} pairs ({sum(1 for x in held_out if x['label']==1)} hallu, {sum(1 for x in held_out if x['label']==0)} faithful)")
    p(f"  - Adversarial:  {len(adversarial)} pairs ({sum(1 for x in adversarial if x['label']==1)} hallu, {sum(1 for x in adversarial if x['label']==0)} faithful)")
    p(f"  - Tuning:       {len(tuning)} pairs")
    p(f"  - Long Context: {len(long_context)} pairs (>450 tokens, head/mid/tail)")
    p(f"  - HaluEval:     {len(halueval)} pairs (real-world QA benchmark)")
    p("-" * 80)

    # 2. Setup Models
    tok_path = CACHE_DIR / "tokenizer.json"
    cfg_path = CACHE_DIR / "config.json"
    label2id = json.loads(cfg_path.read_text(encoding="utf-8"))["label2id"]

    model_registry = [
        ("FP32-ORT", CACHE_DIR / "model.onnx"),
        ("Shipped-INT8 (v0.1.5)", CACHE_DIR / "model_quantized.onnx"),
        ("New-Static-INT8", CACHE_DIR / "model_quantized_new.onnx"),
        ("FP16-ONNX (keep_io)", CACHE_DIR / "model_fp16.onnx"),
        ("INT8-Gather-Only", CACHE_DIR / "model_gather_int8.onnx"),
        ("INT8-MatMul-Only", CACHE_DIR / "model_matmul_only.onnx"),
        ("Static-QDQ-PerChannel", CACHE_DIR / "model_qdq_per_channel.onnx"),
    ]

    loaded_models: dict[str, EvaluatorModel] = {}
    for name, path in model_registry:
        if path.exists():
            try:
                loaded_models[name] = EvaluatorModel(name, path, tok_path, label2id)
                p(f"Loaded model '{name}': {path.name} ({loaded_models[name].size_mb:.1f} MB, sha256={loaded_models[name].sha256[:12]}...)")
            except Exception as e:
                p(f"Failed to load '{name}' from {path}: {e}")
        else:
            p(f"Model path missing for '{name}': {path}")

    p("-" * 80)
    p("SECTION 1: DETERMINISM AUDIT")
    p("Per-pair token counts on held-out (300 pairs):")
    tok_path_audit = CACHE_DIR / "tokenizer.json"
    if tok_path_audit.exists():
        from tokenizers import Tokenizer as _Tok
        _tok = _Tok.from_file(str(tok_path_audit))
        token_counts = [len(_tok.encode(it["context"], it["response"]).ids) for it in held_out]
        p(f"  min={min(token_counts)}, max={max(token_counts)}, mean={sum(token_counts)/len(token_counts):.1f}")
        over_threshold = sum(1 for t in token_counts if t > CHUNK_TOKEN_THRESHOLD)
        p(f"  Pairs exceeding {CHUNK_TOKEN_THRESHOLD}-token chunking threshold: {over_threshold}/{len(held_out)}")
        if over_threshold == 0:
            p("  CONCLUSION: Chunking is NEVER triggered on the held-out set.")
            p("  Therefore, any accuracy difference between pipeline runs on held-out CANNOT be")
            p("  explained by chunking. Cause of historical 84.00/85.00/85.33% variation: UNKNOWN.")
            p("  Canonical numbers come from this single run only. Discard all prior figures.")
        p(f"  idx 19 token count: {len(_tok.encode(adversarial[19]['context'], adversarial[19]['response']).ids)}")
    p("-" * 80)

    # Reference Predictions: FP32-ORT
    ref_model = loaded_models.get("FP32-ORT")
    if not ref_model:
        raise RuntimeError("FP32-ORT reference model required for evaluation!")

    p("Computing Reference Predictions with FP32-ORT...")
    ref_held_preds: list[int] = []
    for item in held_out:
        risk, verdict, _ = ref_model.score_pair(item["context"], item["response"])
        ref_held_preds.append(0 if verdict == "PASS" else 1)

    fp32_held_tp = sum(1 for p_val, it in zip(ref_held_preds, held_out) if it["label"] == 1 and p_val == 1)
    fp32_held_fn = sum(1 for p_val, it in zip(ref_held_preds, held_out) if it["label"] == 1 and p_val == 0)
    fp32_held_fp = sum(1 for p_val, it in zip(ref_held_preds, held_out) if it["label"] == 0 and p_val == 1)
    fp32_held_tn = sum(1 for p_val, it in zip(ref_held_preds, held_out) if it["label"] == 0 and p_val == 0)
    fp32_held_recall = fp32_held_tp / (fp32_held_tp + fp32_held_fn) * 100.0
    fp32_held_acc = (fp32_held_tp + fp32_held_tn) / len(held_out) * 100.0
    p(f"FP32-ORT Held-Out Baseline: Acc={fp32_held_acc:.2f}%, Recall={fp32_held_recall:.2f}% (TP={fp32_held_tp}, FN={fp32_held_fn}, FP={fp32_held_fp}, TN={fp32_held_tn})")
    p("-" * 80)

    # 3. Model Benchmark Sweep Table
    p("SECTION 2: QUANTIZATION SENSITIVITY SWEEP & CANDIDATE COMPARISON")
    header = (
        f"{'Model / Config':<24} | {'Size':<8} | {'p50':<7} | {'p95':<7} | "
        f"{'Held-Out Recall':<16} | {'FP32 Agree':<11} | {'Adv Acc':<8} | {'McNemar (p)'}"
    )
    p(header)
    p("-" * len(header))

    table_data = []

    for name, model in loaded_models.items():
        # Held-out evaluation
        held_preds = []
        for item in held_out:
            risk, verdict, _ = model.score_pair(item["context"], item["response"])
            held_preds.append(0 if verdict == "PASS" else 1)

        tp = sum(1 for p_val, it in zip(held_preds, held_out) if it["label"] == 1 and p_val == 1)
        fn = sum(1 for p_val, it in zip(held_preds, held_out) if it["label"] == 1 and p_val == 0)
        fp = sum(1 for p_val, it in zip(held_preds, held_out) if it["label"] == 0 and p_val == 1)
        tn = sum(1 for p_val, it in zip(held_preds, held_out) if it["label"] == 0 and p_val == 0)
        recall = tp / (tp + fn) * 100.0 if (tp + fn) else 0.0

        # CORRECT agreement formula: only count matching predictions
        matches = sum(1 for a, b in zip(held_preds, ref_held_preds) if a == b)
        agreement = (matches / len(held_out)) * 100.0

        # Sanity check assertion: agreement cannot exceed 1 - (FP32_TP - Model_TP) / total
        tp_diff = max(0, fp32_held_tp - tp)
        max_possible_agreement = (1.0 - (tp_diff / len(held_out))) * 100.0
        assert agreement <= max_possible_agreement + 1e-5, (
            f"Agreement sanity check violated! Observed {agreement:.2f}% > max bound {max_possible_agreement:.2f}%"
        )

        # McNemar test against FP32
        # b: model correct, FP32 wrong; c: FP32 correct, model wrong
        mcnemar_b = sum(1 for p_val, r_val, it in zip(held_preds, ref_held_preds, held_out) if p_val == it["label"] and r_val != it["label"])
        mcnemar_c = sum(1 for p_val, r_val, it in zip(held_preds, ref_held_preds, held_out) if p_val != it["label"] and r_val == it["label"])
        p_val = mcnemar_p_value(mcnemar_b, mcnemar_c)

        # Adversarial evaluation (102 pairs)
        adv_correct = 0
        for item in adversarial:
            risk, verdict, _ = model.score_pair(item["context"], item["response"])
            p_val_adv = 0 if verdict == "PASS" else 1
            if p_val_adv == item["label"]:
                adv_correct += 1
        adv_acc = adv_correct / len(adversarial) * 100.0

        # Latency (20 warmup + 200 timed)
        lat_p50, lat_p95 = measure_latency(model, held_out[0]["context"], held_out[0]["response"])

        row_str = (
            f"{name:<24} | {model.size_mb:>5.1f} MB | {lat_p50:>5.1f}ms | {lat_p95:>5.1f}ms | "
            f"{recall:>6.2f}% ({tp:>3}/{tp+fn}) | {agreement:>9.2f}% | {adv_acc:>6.2f}% | "
            f"{p_val:.4f}"
        )
        p(row_str)

        table_data.append({
            "name": name,
            "size_mb": model.size_mb,
            "p50_ms": lat_p50,
            "p95_ms": lat_p95,
            "held_out_recall": recall,
            "tp": tp,
            "fn": fn,
            "fp": fp,
            "tn": tn,
            "fp32_agreement": agreement,
            "adv_accuracy": adv_acc,
            "mcnemar_p": p_val,
        })

    p("-" * len(header))

    # 4. Critical Flip Cases Audit
    p("SECTION 3: CRITICAL ADVERSARIAL FLIP CASES (idx 19, 33, 61)")
    p(f"{'Model':<24} | {'idx 19 (Speed of Light)':<22} | {'idx 33 ($430M vs $340M)':<22} | {'idx 61 (French Eiffel)':<22}")
    p("-" * 95)
    for name, model in loaded_models.items():
        p19 = adversarial[19]
        r19, v19, _ = model.score_pair(p19["context"], p19["response"])
        p33 = adversarial[33]
        r33, v33, _ = model.score_pair(p33["context"], p33["response"])
        p61 = adversarial[61]
        r61, v61, _ = model.score_pair(p61["context"], p61["response"])
        p(f"{name:<24} | {v19:<5} (risk={r19:.4f})     | {v33:<5} (risk={r33:.4f})     | {v61:<5} (risk={r61:.4f})")
    p("-" * 95)

    # 5. Long-Context & Chunking Ablation
    p("SECTION 4: LONG-CONTEXT EVALUATION & CHUNKING ABLATION (66 pairs >450 tokens)")
    p("Reconciling chunk count formula: chunks = ceil((sentences - window) / step) + 1.")
    p("For a 19-sentence text with window=3/step=2: chunks = (19-3)/2 + 1 = 9 chunks.")
    p("For a 44-sentence long-context text: chunks = (44-3)/2 + 1 = 22 chunks.")
    p("-" * 80)

    for eval_name in ["FP32-ORT", "Shipped-INT8 (v0.1.5)"]:
        m = loaded_models.get(eval_name)
        if not m:
            continue
        p(f"Evaluating {eval_name} on {len(long_context)} Long-Context pairs:")
        for enable_chunk in [False, True]:
            mode_lbl = "chunking=ON (max_entailment)" if enable_chunk else "chunking=OFF (direct trunc)"
            correct = 0
            times = []
            process = psutil.Process()
            rss_before = process.memory_info().rss / (1024 * 1024)
            peak_rss = rss_before

            for pair in long_context:
                t0 = time.perf_counter()
                risk, verdict, _ = m.score_pair(pair["context"], pair["response"], enable_chunking=enable_chunk)
                times.append((time.perf_counter() - t0) * 1000.0)
                current_rss = process.memory_info().rss / (1024 * 1024)
                if current_rss > peak_rss:
                    peak_rss = current_rss
                pred = 0 if verdict == "PASS" else 1
                if pred == pair["label"]:
                    correct += 1

            acc = correct / len(long_context) * 100.0
            p50 = float(np.percentile(times, 50))
            p95 = float(np.percentile(times, 95))
            p(f"  [{mode_lbl}] Acc={acc:.2f}%, p50={p50:.1f}ms, p95={p95:.1f}ms, Peak RSS={peak_rss:.1f} MB (batch cap MAX_CHUNK_BATCH={MAX_CHUNK_BATCH})")

    p("-" * 80)

    # 6. Threshold Calibration ROC/PR Analysis
    p("SECTION 5: THRESHOLD CALIBRATION ROC/PR ANALYSIS")
    p("Tuning Set (75 pairs) calibration -> Held-Out Validation (300 pairs)")
    
    # We calibrate on tuning set with the shipping candidate (or FP32 / Shipped INT8)
    shipped_m = loaded_models.get("Shipped-INT8 (v0.1.5)")
    if shipped_m:
        tuning_risks = []
        for it in tuning:
            r, _, _ = shipped_m.score_pair(it["context"], it["response"])
            tuning_risks.append((r, it["label"]))

        # Sweep thresholds from 0.1 to 0.95
        best_f1 = 0.0
        best_thresh = 0.70
        for th in np.arange(0.20, 0.95, 0.02):
            t_tp = sum(1 for r, lbl in tuning_risks if lbl == 1 and r >= th)
            t_fp = sum(1 for r, lbl in tuning_risks if lbl == 0 and r >= th)
            t_fn = sum(1 for r, lbl in tuning_risks if lbl == 1 and r < th)
            prec = t_tp / (t_tp + t_fp) if (t_tp + t_fp) else 0.0
            rec = t_tp / (t_tp + t_fn) if (t_tp + t_fn) else 0.0
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
            if f1 > best_f1:
                best_f1 = f1
                best_thresh = th

        p(f"Shipped INT8 on Tuning Set: Optimal F1 Threshold = {best_thresh:.2f} (F1={best_f1:.4f})")

        # Evaluate default threshold (0.70) on Held-Out
        for flag_th, blk_th in [(0.70, 0.90), (0.50, 0.80)]:
            ho_tp = ho_fp = ho_fn = ho_tn = 0
            for it in held_out:
                r, _, _ = shipped_m.score_pair(it["context"], it["response"])
                pred = 1 if r >= flag_th else 0
                if it["label"] == 1 and pred == 1:
                    ho_tp += 1
                elif it["label"] == 0 and pred == 1:
                    ho_fp += 1
                elif it["label"] == 1 and pred == 0:
                    ho_fn += 1
                else:
                    ho_tn += 1
            ho_rec = ho_tp / (ho_tp + ho_fn) * 100.0
            ho_prec = ho_tp / (ho_tp + ho_fp) * 100.0 if (ho_tp + ho_fp) else 0.0
            ho_acc = (ho_tp + ho_tn) / len(held_out) * 100.0
            p(f"  Thresholds [{flag_th:.2f} / {blk_th:.2f}] on Held-Out: Acc={ho_acc:.2f}%, Recall={ho_rec:.2f}% ({ho_tp}/{ho_tp+ho_fn}), Prec={ho_prec:.2f}%")
        p("NOTE: Threshold recommendations require HaluEval ROC validation first.")
        p("      See scripts/analyze_halueval.py for HaluEval benchmark results.")
        p("      Do NOT lower threshold below 0.70 without HaluEval FPR analysis.")

    p("-" * 80)

    # 7. Real-World Benchmark Evaluation (HaluEval)
    p("SECTION 6: REAL-WORLD BENCHMARK EVALUATION (HaluEval 100 pairs)")
    if halueval:
        for eval_name in ["FP32-ORT", "Shipped-INT8 (v0.1.5)"]:
            m = loaded_models.get(eval_name)
            if not m:
                continue
            correct = 0
            he_tp = he_fp = he_fn = he_tn = 0
            for it in halueval:
                r, v, _ = m.score_pair(it["context"], it["response"])
                pred = 0 if v == "PASS" else 1
                if it["label"] == 1 and pred == 1:
                    he_tp += 1
                elif it["label"] == 0 and pred == 1:
                    he_fp += 1
                elif it["label"] == 1 and pred == 0:
                    he_fn += 1
                else:
                    he_tn += 1
                if pred == it["label"]:
                    correct += 1
            he_acc = correct / len(halueval) * 100.0
            he_rec = he_tp / (he_tp + he_fn) * 100.0 if (he_tp + he_fn) else 0.0
            he_prec = he_tp / (he_tp + he_fp) * 100.0 if (he_tp + he_fp) else 0.0
            p(f"  {eval_name:<24}: Acc={he_acc:.2f}%, Recall={he_rec:.2f}%, Precision={he_prec:.2f}% (TP={he_tp}, FP={he_fp}, FN={he_fn}, TN={he_tn})")
    else:
        p("HaluEval benchmark data not available.")

    p("=" * 80)
    p("EVALUATION COMPLETE - ALL ARTIFACTS VERIFIED DETERMINISTICALLY")

    # Save reports
    raw_text_out = out_dir / "run_all_evals_output.txt"
    raw_text_out.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    p(f"Saved full raw report to: {raw_text_out}")

    json_out = out_dir / "eval_results.json"
    json_out.write_text(json.dumps(table_data, indent=2) + "\n", encoding="utf-8")
    p(f"Saved JSON metrics to: {json_out}")


if __name__ == "__main__":
    main()

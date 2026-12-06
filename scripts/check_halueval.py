"""HaluEval 500-pair evaluation across shipped, FP32-ORT, and gather-int8 models.

Primary variant: declarative (lowercased question clause, no double period).
Format-confounded variants: raw, full_sentence (template only on <=5-word answers).
Also evaluates qa ("Question: <q> Answer: <a>").

Computes per-row CSVs, accuracy@0.7, recall, FPR (Wilson 95% CIs),
AUROC (cluster bootstrap 95% CI by (context, prompt) group),
paired AUROC differences (shipped vs FP32-ORT, gather-int8 vs shipped),
pairwise win rate (Wilson 95% CI), McNemar paired tests,
and 5-fold group-CV threshold calibration (accuracy & F1 at best threshold).
"""
from __future__ import annotations

import csv
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).parent))
from _report_header import print_report_header

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from halogaurd.scorers.consistency import split_sentences
from halogaurd.scorers.entailment import chunk_context

CACHE_DIR = Path("C:/Users/Kunal/AppData/Local/haloguard/haloguard/Cache/models/nli-deberta-v3-small")
DATASET_PATH = Path("tests/golden_dataset/halueval_500_pairs.jsonl")
OUT_DIR = Path("reports")

MODELS: dict[str, Path] = {
    "shipped": CACHE_DIR / "model_quantized.onnx",
    "FP32-ORT": CACHE_DIR / "model.onnx",
    "gather-int8": Path("tmp_fresh_gather_v2/model_quantized.onnx"),
}

VARIANTS = ["declarative", "qa", "raw", "full_sentence"]
VARIANT_LABELS = {
    "declarative": "declarative (primary)",
    "qa": "qa",
    "raw": "raw (format-confounded)",
    "full_sentence": "full_sentence (format-confounded: <=5w only)",
}


def wilson_ci(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    spread = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return max(0.0, centre - spread), min(1.0, centre + spread)


def auroc(scores: list[float], labels: list[int]) -> float:
    pos = [s for s, l in zip(scores, labels) if l == 1]
    neg = [s for s, l in zip(scores, labels) if l == 0]
    if not pos or not neg:
        return 0.5
    count = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                count += 1.0
            elif p == n:
                count += 0.5
    return count / (len(pos) * len(neg))


def cluster_bootstrap_auroc_and_diff(
    groups_a: list[list[tuple[float, int]]],
    groups_b: list[list[tuple[float, int]]] | None = None,
    n_boot: int = 1000,
    seed: int = 0,
) -> tuple[tuple[float, float], tuple[float, float] | None]:
    rng = random.Random(seed)
    n_groups = len(groups_a)
    aucs_a: list[float] = []
    diffs: list[float] = []
    for _ in range(n_boot):
        idxs = [rng.randrange(n_groups) for _ in range(n_groups)]
        sa = [s for idx in idxs for s, _ in groups_a[idx]]
        la = [l for idx in idxs for _, l in groups_a[idx]]
        auc_a = auroc(sa, la)
        aucs_a.append(auc_a)
        if groups_b is not None:
            sb = [s for idx in idxs for s, _ in groups_b[idx]]
            lb = [l for idx in idxs for _, l in groups_b[idx]]
            diffs.append(auc_a - auroc(sb, lb))
    aucs_a.sort()
    ci_a = (aucs_a[int(0.025 * n_boot)], aucs_a[min(n_boot - 1, int(0.975 * n_boot))])
    ci_d = None
    if groups_b is not None:
        diffs.sort()
        ci_d = (diffs[int(0.025 * n_boot)], diffs[min(n_boot - 1, int(0.975 * n_boot))])
    return ci_a, ci_d


def mcnemar_exact_or_chi2(preds_a: list[int], preds_b: list[int], labels: list[int]) -> tuple[int, int, float]:
    b = 0
    c = 0
    for pa, pb, y in zip(preds_a, preds_b, labels):
        ca = pa == y
        cb = pb == y
        if ca and not cb:
            b += 1
        elif cb and not ca:
            c += 1
    n = b + c
    if n == 0:
        return b, c, 1.0
    if n <= 25:
        k = min(b, c)
        p = sum(math.comb(n, i) * (0.5 ** n) for i in range(k + 1)) * 2.0
        return b, c, min(1.0, p)
    chi2 = ((abs(b - c) - 1) ** 2) / n
    p = math.erfc(math.sqrt(chi2 / 2.0))
    return b, c, p


def q_a_to_declarative(question: str, answer: str) -> str:
    q = question.rstrip("?").strip()
    if q:
        q = q[0].lower() + q[1:]
    a = answer.strip()
    suffix = "" if a.endswith((".", "!", "?")) else "."
    return f"According to the context, {q}: {a}{suffix}"


def build_hypothesis(row: dict[str, Any], variant: str) -> str:
    prompt = row.get("prompt", "")
    resp = row["response"]
    if variant == "raw":
        return resp
    if variant == "declarative":
        return q_a_to_declarative(prompt, resp)
    if variant == "full_sentence":
        return q_a_to_declarative(prompt, resp) if len(resp.split()) <= 5 else resp
    if variant == "qa":
        return f"Question: {prompt} Answer: {resp}"
    raise ValueError(f"Unknown variant: {variant}")


def run_nli(sess: ort.InferenceSession, tok: Tokenizer, context: str, hypothesis: str) -> tuple[float, float, float]:
    enc = tok.encode(context, hypothesis)
    ids = np.array([enc.ids[:512]], dtype=np.int64)
    mask = np.array([enc.attention_mask[:512]], dtype=np.int64)
    logits = sess.run(None, {"input_ids": ids, "attention_mask": mask})[0][0]
    m = max(float(x) for x in logits)
    exps = [math.exp(float(x) - m) for x in logits]
    tot = sum(exps)
    probs = [e / tot for e in exps]
    return probs[1], probs[2], probs[0]


def f1_score(preds: list[int], labels: list[int]) -> float:
    tp = sum(1 for p, y in zip(preds, labels) if p == 1 and y == 1)
    fp = sum(1 for p, y in zip(preds, labels) if p == 1 and y == 0)
    fn = sum(1 for p, y in zip(preds, labels) if p == 0 and y == 1)
    denom = 2 * tp + fp + fn
    return (2 * tp / denom) if denom else 0.0


def group_cv_threshold_eval(
    group_keys: list[tuple[str, str]],
    rows: list[dict[str, Any]],
    scores: list[float],
    n_folds: int = 5,
    seed: int = 0,
) -> dict[str, Any]:
    unique_groups = list(dict.fromkeys(group_keys))
    rng = random.Random(seed)
    shuffled = unique_groups[:]
    rng.shuffle(shuffled)
    fold_of_group = {g: i % n_folds for i, g in enumerate(shuffled)}

    thresholds = [round(0.05 * k, 2) for k in range(1, 20)]
    oof_preds: list[int] = [0] * len(rows)
    fold_thresholds: list[float] = []

    for fold in range(n_folds):
        train_idx = [i for i, g in enumerate(group_keys) if fold_of_group[g] != fold]
        val_idx = [i for i, g in enumerate(group_keys) if fold_of_group[g] == fold]
        best_t = 0.70
        best_acc = -1.0
        for t in thresholds:
            corr = sum(
                1 for i in train_idx if (1 if scores[i] >= t else 0) == rows[i]["label"]
            )
            acc = corr / len(train_idx)
            if acc > best_acc:
                best_acc = acc
                best_t = t
        fold_thresholds.append(best_t)
        for i in val_idx:
            oof_preds[i] = 1 if scores[i] >= best_t else 0

    labels = [r["label"] for r in rows]
    correct = sum(1 for p, y in zip(oof_preds, labels) if p == y)
    acc = correct / len(labels)
    acc_ci = wilson_ci(correct, len(labels))
    f1 = f1_score(oof_preds, labels)

    # Cluster bootstrap CI for OOF F1
    grp_oof: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    for g, p, y in zip(group_keys, oof_preds, labels):
        grp_oof[g].append((p, y))
    grp_list = list(grp_oof.values())
    f1_boots: list[float] = []
    boot_rng = random.Random(seed)
    for _ in range(1000):
        samp = [grp_list[boot_rng.randrange(len(grp_list))] for _ in range(len(grp_list))]
        f1_boots.append(f1_score([p for g in samp for p, _ in g], [y for g in samp for _, y in g]))
    f1_boots.sort()
    f1_ci = (f1_boots[25], f1_boots[975])

    return {
        "fold_thresholds": fold_thresholds,
        "oof_acc": acc,
        "oof_acc_ci": acc_ci,
        "oof_f1": f1,
        "oof_f1_ci": f1_ci,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print_report_header(MODELS)

    raw_lines = [l for l in DATASET_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [json.loads(l) for l in raw_lines]
    tok = Tokenizer.from_file(str(CACHE_DIR / "tokenizer.json"))

    n_pos = sum(1 for r in rows if r["label"] == 1)
    n_neg = sum(1 for r in rows if r["label"] == 0)
    group_keys = [(r["context"], r.get("prompt", "")) for r in rows]
    groups: dict[tuple[str, str], list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for idx, r in enumerate(rows):
        groups[(r["context"], r.get("prompt", ""))].append((idx + 1, r))
    missing_partner = [k for k, v in groups.items() if len(v) != 2 or {x[1]["label"] for x in v} != {0, 1}]

    print("\n--- PROVENANCE & DATASET STRUCTURE ---")
    print("Source:              RUCAIBox/HaluEval (GitHub main: data/qa_data.json, MIT License)")
    print("Builder script:      scripts/download_halueval_sample.py (100-pair) + commit 6cf9a98 (500-pair expansion, seed=42, random.sample)")
    print(f"Total rows:          {len(rows)} (label=0 faithful: {n_neg}, label=1 hallucinated: {n_pos})")
    print(f"Paired groups:       {len(groups)} unique (context, prompt) groups")
    print(f"Missing partner:     {len(missing_partner)} groups")

    print("\n--- ENTAILMENT SCORER PROMPT USAGE ---")
    print("EntailmentScorer.score(prompt, response, context) in src/haloguard/scorers/entailment.py")
    print("ignores `prompt` and encodes (context, response) directly.")

    print("\n--- DECLARATIVE TEMPLATE & 5 EXAMPLES PER VARIANT ---")
    print('Template: q = question.rstrip("?").strip(); q = q[0].lower() + q[1:]; a = answer.strip(); suffix = "" if a.endswith((".", "!", "?")) else "."; f"According to the context, {q}: {a}{suffix}"')
    for var in VARIANTS:
        print(f"\nVariant: {VARIANT_LABELS[var]}")
        for i in range(5):
            print(f"  [{i+1}] line={i+1} label={rows[i]['label']} -> {build_hypothesis(rows[i], var)}")

    sample_ctx = rows[0]["context"]
    sents = split_sentences(sample_ctx)
    chunks = chunk_context(sample_ctx, window=3, step=2)
    print("\n--- FUSED SENTENCE SPLITTING & CHUNKING ---")
    print(f"Line 1 context chars={len(sample_ctx)}, split_sentences count={len(sents)}, chunk_context count={len(chunks)}")

    all_metrics: list[dict[str, Any]] = []
    per_model_var_preds: dict[tuple[str, str], list[int]] = {}
    per_model_var_scores: dict[tuple[str, str], list[float]] = {}
    per_model_var_groups: dict[tuple[str, str], list[list[tuple[float, int]]]] = {}
    per_model_var_rows: dict[tuple[str, str], list[dict[str, Any]]] = {}

    unique_group_order = list(dict.fromkeys(group_keys))

    for m_name, m_path in MODELS.items():
        sess = ort.InferenceSession(str(m_path), providers=["CPUExecutionProvider"])
        for var in VARIANTS:
            csv_path = OUT_DIR / f"halueval_{m_name}_{var}.csv"
            row_records: list[dict[str, Any]] = []
            scores: list[float] = []
            labels: list[int] = []
            preds: list[int] = []

            for i, r in enumerate(rows):
                hyp = build_hypothesis(r, var)
                ent, neu, con = run_nli(sess, tok, r["context"], hyp)
                risk = 1.0 - ent
                pred = 1 if risk >= 0.70 else 0
                scores.append(risk)
                labels.append(r["label"])
                preds.append(pred)
                row_records.append({
                    "line_no": i + 1,
                    "label": r["label"],
                    "pred": pred,
                    "risk": f"{risk:.6f}",
                    "p_entail": f"{ent:.6f}",
                    "p_neutral": f"{neu:.6f}",
                    "p_contra": f"{con:.6f}",
                    "context": r["context"],
                    "prompt": r.get("prompt", ""),
                    "response": r["response"],
                    "hypothesis": hyp,
                })

            with csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(row_records[0].keys()))
                writer.writeheader()
                writer.writerows(row_records)

            per_model_var_preds[(m_name, var)] = preds
            per_model_var_scores[(m_name, var)] = scores
            per_model_var_rows[(m_name, var)] = row_records

            grp_map: dict[tuple[str, str], list[tuple[float, int]]] = defaultdict(list)
            grp_scores: dict[tuple[str, str], dict[int, float]] = defaultdict(dict)
            for r, s in zip(rows, scores):
                key = (r["context"], r.get("prompt", ""))
                grp_map[key].append((s, r["label"]))
                grp_scores[key][r["label"]] = s

            grp_ordered = [grp_map[k] for k in unique_group_order]
            per_model_var_groups[(m_name, var)] = grp_ordered

            tp = sum(1 for p, y in zip(preds, labels) if p == 1 and y == 1)
            fp = sum(1 for p, y in zip(preds, labels) if p == 1 and y == 0)
            fn = sum(1 for p, y in zip(preds, labels) if p == 0 and y == 1)
            tn = sum(1 for p, y in zip(preds, labels) if p == 0 and y == 0)
            n = len(labels)
            acc = (tp + tn) / n
            rec = tp / (tp + fn)
            fpr = fp / (fp + tn)
            acc_ci = wilson_ci(tp + tn, n)
            rec_ci = wilson_ci(tp, tp + fn)
            fpr_ci = wilson_ci(fp, fp + tn)

            auc = auroc(scores, labels)
            auc_ci, _ = cluster_bootstrap_auroc_and_diff(grp_ordered, None, n_boot=1000, seed=0)

            paired_wins = sum(1 for d in grp_scores.values() if 0 in d and 1 in d and d[0] < d[1])
            paired_total = sum(1 for d in grp_scores.values() if 0 in d and 1 in d)
            win_rate = paired_wins / paired_total if paired_total else 0.0
            win_ci = wilson_ci(paired_wins, paired_total)

            fp_recs = [rec_row for rec_row in row_records if rec_row["label"] == 0 and rec_row["pred"] == 1]
            fp_neu = sum(
                1 for rec_row in fp_recs
                if float(rec_row["p_neutral"]) >= float(rec_row["p_contra"])
                and float(rec_row["p_neutral"]) >= float(rec_row["p_entail"])
            )
            neu_share = (fp_neu / len(fp_recs)) if fp_recs else 0.0

            all_metrics.append({
                "model": m_name,
                "variant": VARIANT_LABELS[var],
                "acc": f"{acc:.4f}",
                "acc_ci": f"[{acc_ci[0]:.4f}, {acc_ci[1]:.4f}]",
                "auroc": f"{auc:.4f}",
                "auroc_ci": f"[{auc_ci[0]:.4f}, {auc_ci[1]:.4f}]",
                "recall": f"{rec:.4f}",
                "recall_ci": f"[{rec_ci[0]:.4f}, {rec_ci[1]:.4f}]",
                "fpr": f"{fpr:.4f}",
                "fpr_ci": f"[{fpr_ci[0]:.4f}, {fpr_ci[1]:.4f}]",
                "win_rate": f"{win_rate:.4f}",
                "win_ci": f"[{win_ci[0]:.4f}, {win_ci[1]:.4f}]",
                "fp": fp,
                "fn": fn,
                "fp_neu_dom": fp_neu,
                "fp_neu_share": f"{neu_share:.4f}",
                "csv": csv_path.as_posix(),
            })

    sum_csv = OUT_DIR / "halueval_summary.csv"
    with sum_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_metrics[0].keys()))
        writer.writeheader()
        writer.writerows(all_metrics)

    print("\n--- HALUEVAL 500-PAIR SUMMARY (threshold=0.70, cluster bootstrap n=1000 seed=0) ---")
    for m in all_metrics:
        print(
            f"{m['model']:<12} | {m['variant']:<43} | Acc={float(m['acc'])*100:5.1f}% {m['acc_ci']} | "
            f"AUROC={m['auroc']} {m['auroc_ci']} | Rec={float(m['recall'])*100:5.1f}% {m['recall_ci']} | "
            f"FPR={float(m['fpr'])*100:5.1f}% {m['fpr_ci']} | Win={float(m['win_rate'])*100:5.1f}% {m['win_ci']} | "
            f"FP_neu={m['fp_neu_dom']}/{m['fp']} ({float(m['fp_neu_share'])*100:5.1f}%)"
        )

    print("\n--- PAIRED AUROC DIFFERENCE (CLUSTER BOOTSTRAP n=1000, seed=0) ---")
    y_all = [r["label"] for r in rows]
    for var in VARIANTS:
        vlabel = VARIANT_LABELS[var]
        for ma, mb in [("shipped", "FP32-ORT"), ("gather-int8", "shipped")]:
            auc_a = auroc(per_model_var_scores[(ma, var)], y_all)
            auc_b = auroc(per_model_var_scores[(mb, var)], y_all)
            _, diff_ci = cluster_bootstrap_auroc_and_diff(
                per_model_var_groups[(ma, var)],
                per_model_var_groups[(mb, var)],
                n_boot=1000,
                seed=0,
            )
            assert diff_ci is not None
            print(
                f"  {vlabel:<43} | {ma} - {mb}: diff={auc_a - auc_b:+.4f} "
                f"95% CI [{diff_ci[0]:+.4f}, {diff_ci[1]:+.4f}]"
            )

    print("\n--- MCNEMAR PAIRED TESTS BETWEEN MODELS (threshold=0.70) ---")
    for var in VARIANTS:
        vlabel = VARIANT_LABELS[var]
        for ma, mb in [("shipped", "FP32-ORT"), ("gather-int8", "FP32-ORT"), ("gather-int8", "shipped")]:
            b, c, pval = mcnemar_exact_or_chi2(
                per_model_var_preds[(ma, var)], per_model_var_preds[(mb, var)], y_all
            )
            print(f"  {vlabel:<43} | {ma} vs {mb}: {ma}_only={b}, {mb}_only={c}, p={pval:.4e}")

    print("\n--- 5-FOLD GROUP-CV THRESHOLD CALIBRATION (declarative primary variant) ---")
    for m_name in MODELS:
        cv_res = group_cv_threshold_eval(group_keys, rows, per_model_var_scores[(m_name, "declarative")], n_folds=5, seed=0)
        print(
            f"  {m_name:<12} | fold_t={cv_res['fold_thresholds']} | "
            f"OOF Acc={cv_res['oof_acc']*100:5.1f}% [{cv_res['oof_acc_ci'][0]:.4f}, {cv_res['oof_acc_ci'][1]:.4f}] | "
            f"OOF F1={cv_res['oof_f1']:.4f} [{cv_res['oof_f1_ci'][0]:.4f}, {cv_res['oof_f1_ci'][1]:.4f}]"
        )

    print("\n--- 10 FALSE POSITIVE ROWS (FP32-ORT, declarative primary) ---")
    fp_rows = [r for r in per_model_var_rows[("FP32-ORT", "declarative")] if r["label"] == 0 and r["pred"] == 1][:10]
    for r in fp_rows:
        print(
            f"line={r['line_no']} p_entail={r['p_entail']} p_neutral={r['p_neutral']} "
            f"p_contra={r['p_contra']} risk={r['risk']} response={r['response']!r}"
        )

    print("\n--- 10 FALSE NEGATIVE ROWS (FP32-ORT, declarative primary) ---")
    fn_rows = [r for r in per_model_var_rows[("FP32-ORT", "declarative")] if r["label"] == 1 and r["pred"] == 0][:10]
    for r in fn_rows:
        print(
            f"line={r['line_no']} p_entail={r['p_entail']} p_neutral={r['p_neutral']} "
            f"p_contra={r['p_contra']} risk={r['risk']} response={r['response']!r}"
        )


if __name__ == "__main__":
    main()

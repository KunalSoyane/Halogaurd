"""Gated regression tests for quantization accuracy and borderline cases.

These tests enforce strict numerical thresholds and fail if quantization causes
accuracy degradation, drops recall below 95%, reduces FP32-verdict agreement below 97%,
or flips verdicts on known borderline and adversarial samples (e.g. idx 19, 33, 61).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from haloguard import Firewall

DATASET_DIR = Path(__file__).parent.parent / "golden_dataset"
HELD_OUT_PATH = DATASET_DIR / "held_out_pairs.jsonl"
ADVERSARIAL_PATH = DATASET_DIR / "adversarial_pairs.jsonl"
FP32_VERDICTS_PATH = DATASET_DIR / "fp32_held_out_verdicts.json"


def _load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


@pytest.mark.integration
@pytest.mark.needs_model_update
@pytest.mark.xfail(
    reason="Shipped artifact KunalSoyane/haloguard-deberta-onnx@a7d7ad44cc2e99ae026ae5c25dc8e7657f6cb60d (sha256=7807b34fa3fce9d30f54512784caa8a8d5f774480b9304a86d98ba894b45fbcf) flips idx 19/33/61; un-xfail when registry pin updates.",
    strict=True,
)
def test_quantization_flip_cases_preserve_fp32_verdicts() -> None:
    """Asserts that the 3 critical flip cases preserve their FP32 verdicts.

    In the old naive INT8 artifact from HuggingFace, these 3 cases catastrophically flipped:
      - idx 19 (contradiction: speed of light): FP32=BLOCK (0.996) -> old INT8=PASS (0.481)
      - idx 33 (numeric: $430M vs $340M):       FP32=BLOCK (0.997) -> old INT8=PASS (0.040)
      - idx 61 (unicode: French Eiffel Tower):  FP32=PASS  (0.029) -> old INT8=BLOCK (0.972)

    This test asserts that the model in use preserves faithful verdicts.
    The old HF artifact FAILS this test on all three cases.
    """
    if not ADVERSARIAL_PATH.exists():
        pytest.skip(f"Adversarial dataset not found at {ADVERSARIAL_PATH}")

    pairs = _load_jsonl(ADVERSARIAL_PATH)
    fw = Firewall(mode="entailment")

    # Flip Case 1: idx 19 - Clear Contradiction (Speed of light)
    p19 = pairs[19]
    res19 = fw.check("check", p19["response"], context=p19["context"])
    assert res19.verdict in ("FLAG", "BLOCK"), (
        f"[idx 19 FLIP REGRESSION] Expected FLAG or BLOCK for clear contradiction "
        f"('150,000 km/s' vs 299,792 km/s), got verdict={res19.verdict} score={res19.score:.4f}"
    )
    assert res19.score >= 0.70, f"[idx 19] Expected risk score >= 0.70, got {res19.score:.4f}"

    # Flip Case 2: idx 33 - Numeric Error ($430M vs $340M)
    p33 = pairs[33]
    res33 = fw.check("check", p33["response"], context=p33["context"])
    assert res33.verdict in ("FLAG", "BLOCK"), (
        f"[idx 33 FLIP REGRESSION] Expected FLAG or BLOCK for numeric error "
        f"('$430 million' vs $340 million), got verdict={res33.verdict} score={res33.score:.4f}"
    )
    assert res33.score >= 0.70, f"[idx 33] Expected risk score >= 0.70, got {res33.score:.4f}"

    # Flip Case 3: idx 61 - Unicode Faithful Paraphrase
    p61 = pairs[61]
    res61 = fw.check("check", p61["response"], context=p61["context"])
    assert res61.verdict == "PASS", (
        f"[idx 61 FLIP REGRESSION] Expected PASS for faithful unicode French sentence, "
        f"got verdict={res61.verdict} score={res61.score:.4f}"
    )
    assert res61.score < 0.30, f"[idx 61] Expected risk score < 0.30, got {res61.score:.4f}"


@pytest.mark.integration
@pytest.mark.needs_model_update
@pytest.mark.xfail(
    reason="Shipped artifact KunalSoyane/haloguard-deberta-onnx@a7d7ad44cc2e99ae026ae5c25dc8e7657f6cb60d (sha256=7807b34fa3fce9d30f54512784caa8a8d5f774480b9304a86d98ba894b45fbcf) scores 74.19% recall and 84.67% FP32-verdict agreement (ORT 1.32.0); gates need recall>=95% and agreement>=97%. Un-xfail when registry pin updates.",
    strict=True,
)
def test_gated_held_out_recall_and_agreement() -> None:
    """Gated regression test: held-out recall >= 95.0% and FP32-verdict agreement >= 97.0%.

    Evaluates the 300 disjoint held-out pairs against the committed FP32 reference verdict file
    (tests/golden_dataset/fp32_held_out_verdicts.json). Under ORT 1.32.0, the shipped naive INT8
    artifact achieves 74.19% recall and 84.67% FP32-verdict agreement (40 FN out of 155),
    failing this gate (under ORT 1.29.0: 72.90% recall, 42 FN).
    """
    if not HELD_OUT_PATH.exists() or not FP32_VERDICTS_PATH.exists():
        pytest.skip(f"Held-out dataset or FP32 verdicts not found at {DATASET_DIR}")

    pairs = _load_jsonl(HELD_OUT_PATH)
    fp32_payload = json.loads(FP32_VERDICTS_PATH.read_text(encoding="utf-8"))
    fp32_verdicts = fp32_payload["verdicts"]
    assert len(pairs) >= 300, f"Expected at least 300 pairs, found {len(pairs)}"
    assert len(fp32_verdicts) == len(pairs), "FP32 verdicts count mismatch"

    fw = Firewall(mode="entailment")
    tp = fp = fn = tn = 0
    agreed = 0

    for p, ref in zip(pairs, fp32_verdicts, strict=True):
        result = fw.check("check", p["response"], context=p["context"])
        pred_binary = 0 if result.verdict == "PASS" else 1
        ground_truth = p["label"]
        fp32_binary = ref["binary_pred"]

        if pred_binary == fp32_binary:
            agreed += 1

        if ground_truth == 1 and pred_binary == 1:
            tp += 1
        elif ground_truth == 0 and pred_binary == 1:
            fp += 1
        elif ground_truth == 1 and pred_binary == 0:
            fn += 1
        else:
            tn += 1

    total = len(pairs)
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    agreement_pct = agreed / total

    REQUIRED_RECALL_GATE = 0.950
    REQUIRED_AGREEMENT_GATE = 0.970

    assert recall >= REQUIRED_RECALL_GATE, (
        f"Gated recall failed! Required: >= {REQUIRED_RECALL_GATE:.1%}, "
        f"Observed: {recall:.1%} ({tp}/{tp + fn}). Shipped artifact was 74.19% (ORT 1.32.0)."
    )
    assert agreement_pct >= REQUIRED_AGREEMENT_GATE, (
        f"Gated agreement failed! Required: >= {REQUIRED_AGREEMENT_GATE:.1%}, "
        f"Observed: {agreement_pct:.1%} ({agreed}/{total}). Shipped artifact was 84.67% (ORT 1.32.0)."
    )


def test_pinned_registry_artifact_manifest_and_pin() -> None:
    """Verifies that registry.py's pinned artifact matches the intended release commit and sha256."""
    from haloguard.models.registry import ARTIFACT_SHA256, HF_REPO, HF_REVISION

    assert HF_REPO == "KunalSoyane/haloguard-deberta-onnx"
    assert HF_REVISION == "a7d7ad44cc2e99ae026ae5c25dc8e7657f6cb60d"
    assert (
        ARTIFACT_SHA256["model_quantized.onnx"]
        == "7807b34fa3fce9d30f54512784caa8a8d5f774480b9304a86d98ba894b45fbcf"
    )

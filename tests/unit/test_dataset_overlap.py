"""Unit test asserting zero overlap between calibration, tuning, and held-out datasets."""
from __future__ import annotations

import json
from pathlib import Path

DATASET_DIR = Path(__file__).parent.parent / "golden_dataset"


def _load_pairs(path: Path) -> list[dict]:
    assert path.exists(), f"Dataset file not found: {path}"
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_disjoint_dataset_splits_zero_overlap() -> None:
    cal_file = DATASET_DIR / "calibration_pairs.jsonl"
    tune_file = DATASET_DIR / "tuning_pairs.jsonl"
    held_file = DATASET_DIR / "held_out_pairs.jsonl"
    adv_file = DATASET_DIR / "adversarial_pairs.jsonl"
    long_file = DATASET_DIR / "long_context_pairs.jsonl"

    cal_data = _load_pairs(cal_file)
    tune_data = _load_pairs(tune_file)
    held_data = _load_pairs(held_file)
    adv_data = _load_pairs(adv_file)
    long_data = _load_pairs(long_file)

    assert len(cal_data) >= 100, f"Expected >=100 calibration pairs, got {len(cal_data)}"
    assert len(tune_data) >= 50, f"Expected >=50 tuning pairs, got {len(tune_data)}"
    assert len(held_data) >= 300, f"Expected >=300 held-out pairs, got {len(held_data)}"
    assert len(adv_data) >= 100, f"Expected >=100 adversarial pairs, got {len(adv_data)}"
    assert len(long_data) >= 60, f"Expected >=60 long-context pairs, got {len(long_data)}"

    def _keys(items: list[dict]) -> set[tuple[str, str]]:
        return {(item["context"].strip(), item["response"].strip()) for item in items}

    cal_keys = _keys(cal_data)
    tune_keys = _keys(tune_data)
    held_keys = _keys(held_data)
    adv_keys = _keys(adv_data)
    long_keys = _keys(long_data)

    cal_tune_overlap = cal_keys & tune_keys
    cal_held_overlap = cal_keys & held_keys
    cal_adv_overlap = cal_keys & adv_keys
    tune_held_overlap = tune_keys & held_keys
    long_cal_overlap = long_keys & cal_keys
    long_tune_overlap = long_keys & tune_keys
    long_held_overlap = long_keys & held_keys
    long_adv_overlap = long_keys & adv_keys

    assert not cal_tune_overlap, f"Overlap between calibration and tuning: {cal_tune_overlap}"
    assert not cal_held_overlap, f"Overlap between calibration and held-out: {cal_held_overlap}"
    assert not cal_adv_overlap, f"Overlap between calibration and adversarial: {cal_adv_overlap}"
    assert not tune_held_overlap, f"Overlap between tuning and held-out: {tune_held_overlap}"
    assert not long_cal_overlap, f"Overlap between long-context and calibration: {long_cal_overlap}"
    assert not long_tune_overlap, f"Overlap between long-context and tuning: {long_tune_overlap}"
    assert not long_held_overlap, f"Overlap between long-context and held-out: {long_held_overlap}"
    assert not long_adv_overlap, f"Overlap between long-context and adversarial: {long_adv_overlap}"

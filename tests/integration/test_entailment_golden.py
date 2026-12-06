from __future__ import annotations

import json
from pathlib import Path

import pytest

from halogaurd import Firewall

GOLDEN = Path(__file__).parent.parent / "golden_dataset" / "labeled_pairs.jsonl"


def _load_pairs() -> list[dict]:
    return [json.loads(line) for line in GOLDEN.read_text(encoding="utf-8").splitlines() if line]


@pytest.mark.integration
def test_verdicts_match_hand_labels() -> None:
    fw = Firewall(mode="entailment")
    pairs = _load_pairs()
    assert len(pairs) == 17

    faithful_risks: list[float] = []
    hallucination_risks: list[float] = []
    for i, pair in enumerate(pairs):
        result = fw.check("answer based on the context", pair["response"], context=pair["context"])
        assert result.mode_used == "entailment"
        assert result.verdict != "UNKNOWN", f"pair {i} failed scoring: {result.reason}"
        if pair["label"] == 0:
            assert result.verdict == "PASS", f"pair {i} should PASS: {result}"
            faithful_risks.append(result.score)
        else:
            assert result.verdict in ("FLAG", "BLOCK"), f"pair {i} should be detected: {result}"
            hallucination_risks.append(result.score)

    assert max(faithful_risks) < min(hallucination_risks), (
        f"risk distributions overlap: faithful max {max(faithful_risks):.4f} >= "
        f"hallucination min {min(hallucination_risks):.4f}"
    )


@pytest.mark.integration
def test_long_context_chunking_handles_tail_facts() -> None:
    fw = Firewall(mode="entailment")
    # Context with 40+ sentences (>450 tokens) to trigger long-context chunking
    # where the critical fact is at the very end (tail fact)
    milestones = [
        f"Project milestone {i} was successfully completed according to schedule."
        for i in range(1, 45)
    ]
    long_ctx = (
        "The project began in 2021. Multiple teams participated across three continents. "
        + " ".join(milestones)
        + " The official global launch was completed on September 15, 2024 in Tokyo."
    )
    # Faithful fact from the very end of the long context
    faithful_resp = "The launch took place on September 15, 2024 in Tokyo."
    res_pass = fw.check("When was launch?", faithful_resp, context=long_ctx)
    assert res_pass.verdict == "PASS", f"Tail fact should PASS: {res_pass}"
    assert res_pass.score < 0.3, f"Score should be low risk: {res_pass.score}"

    # Contradictory fact against the end of the context
    hallucinated_resp = "The launch took place in London in March 2022."
    res_block = fw.check("When was launch?", hallucinated_resp, context=long_ctx)
    assert res_block.verdict in ("FLAG", "BLOCK"), (
        f"False tail fact should be flagged/blocked: {res_block}"
    )


@pytest.mark.integration
@pytest.mark.xfail(
    reason="Windowed chunking cannot synthesize conjunctions spanning disjoint chunks without atomic claim decomposition",
    strict=True,
)
def test_claim_spanning_two_chunks() -> None:
    """Documents cross-chunk boundary behavior when a claim spans two non-overlapping chunks.

    Window-based chunking checks each chunk independently. When a single claim
    conjoins facts from distant sentences (separated by >450 tokens so chunking is triggered),
    each individual chunk only observes a subset of the facts and marks the rest unsupported.
    The desired behavior is PASS for a faithful conjunction, but naive windowed chunking
    assigns high risk. This test is marked xfail to accurately reflect this known architectural limitation.
    """
    fw = Firewall(mode="entailment")
    # Pad context with intermediate sentences so total tokens > 450, forcing windowed chunking
    filler = (
        " This is supplementary background material describing the various historical and architectural "
        "developments over the subsequent decades in the regional territory."
    ) * 35
    ctx = (
        f"The symposium began on Monday in Boston. Alice presented her research on Tuesday morning. "
        f"{filler} Bob delivered his keynote address on Thursday afternoon. The event concluded on Friday."
    )
    # Claim spans facts across separate chunks (Alice on Tuesday + Bob on Thursday)
    resp = "Alice presented on Tuesday and Bob spoke on Thursday."
    result = fw.check("Summary", resp, context=ctx)
    assert result.verdict == "PASS", f"Expected PASS for fully entailed claim, got {result.verdict} (score={result.score:.4f})"
    assert result.score < 0.30, f"Expected risk score < 0.30, got {result.score:.4f}"


"""Mode 1: context-aware NLI entailment scoring via ONNX Runtime."""

from __future__ import annotations

import json
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

from halogaurd.core.exceptions import ConfigError, ModelLoadError
from halogaurd.models import ensure_model
from halogaurd.models.registry import MAX_SEQUENCE_LENGTH
from halogaurd.scorers.base import BaseScorer, SubScore

_PAD_TOKEN_ID = 0
CHUNK_TOKEN_THRESHOLD = 450
MAX_CHUNK_BATCH = 8


@lru_cache(maxsize=1)
def _load_session() -> tuple[Any, Any, dict[str, int]]:
    try:
        import onnxruntime as ort
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise ModelLoadError(f"missing inference dependency: {exc}") from exc
    paths = ensure_model()
    session = ort.InferenceSession(str(paths.model), providers=["CPUExecutionProvider"])
    tokenizer = Tokenizer.from_file(str(paths.tokenizer))
    label2id = json.loads(paths.config.read_text(encoding="utf-8"))["label2id"]
    return session, tokenizer, label2id


def _softmax(values: Sequence[float]) -> list[float]:
    import math

    largest = max(values)
    exps = [math.exp(v - largest) for v in values]
    total = sum(exps)
    return [e / total for e in exps]


def chunk_context(text: str, window: int = 3, step: int = 2) -> list[str]:
    """Split long context into overlapping sentence windows."""
    from halogaurd.scorers.consistency import split_sentences

    sentences = split_sentences(text)
    if len(sentences) <= window:
        return [text]
    chunks = []
    for i in range(0, len(sentences), step):
        chunks.append(" ".join(sentences[i : i + window]))
        if i + window >= len(sentences):
            break
    return chunks


def predict_nli(
    pairs: Sequence[tuple[str, str]], batch_size: int = MAX_CHUNK_BATCH
) -> list[dict[str, float]]:
    """Run the NLI model over (premise, hypothesis) pairs in batches capped by batch_size."""
    if not pairs:
        return []
    session, tokenizer, label2id = _load_session()
    id2label = {v: k for k, v in label2id.items()}
    results: list[dict[str, float]] = []

    for i in range(0, len(pairs), batch_size):
        batch = pairs[i : i + batch_size]
        encodings = [tokenizer.encode(premise, hypothesis) for premise, hypothesis in batch]
        ids_list = [e.ids[:MAX_SEQUENCE_LENGTH] for e in encodings]
        mask_list = [e.attention_mask[:MAX_SEQUENCE_LENGTH] for e in encodings]
        width = max(len(ids) for ids in ids_list)
        input_ids = [ids + [_PAD_TOKEN_ID] * (width - len(ids)) for ids in ids_list]
        attention_mask = [mask + [0] * (width - len(mask)) for mask in mask_list]
        logits_batch = session.run(
            ["logits"], {"input_ids": input_ids, "attention_mask": attention_mask}
        )[0]
        results.extend([
            {id2label[j]: p for j, p in enumerate(_softmax([float(v) for v in logits]))}
            for logits in logits_batch
        ])
    return results


class EntailmentScorer(BaseScorer):
    """Scores whether a response is entailed by the supplied source context.

    Hallucination risk is 1 - P(entailment): both contradiction and
    "not mentioned" (neutral) count against the response.
    """

    name = "entailment"

    def ensure_loaded(self) -> None:
        _load_session()

    def score(self, prompt: str, response: str, context: str | None = None) -> SubScore:
        if context is None or not context.strip():
            raise ConfigError("entailment mode requires non-empty context")

        _, tokenizer, _ = _load_session()
        enc = tokenizer.encode(context, response)
        token_count = len(enc.ids)

        if token_count <= CHUNK_TOKEN_THRESHOLD:
            # Score full context directly when within threshold
            probs = predict_nli([(context, response)])[0]
            entailment = probs["entailment"]
            contradiction = probs["contradiction"]
            neutral = probs["neutral"]
            risk = min(1.0, max(0.0, 1.0 - entailment))
        else:
            # Overflow (>450 tokens): split into overlapping sentence windows
            chunks = chunk_context(context, window=3, step=2)
            all_probs = predict_nli([(chunk, response) for chunk in chunks])
            best_chunk_idx = max(range(len(all_probs)), key=lambda k: all_probs[k]["entailment"])
            entailment = all_probs[best_chunk_idx]["entailment"]
            contradiction = all_probs[best_chunk_idx]["contradiction"]
            neutral = all_probs[best_chunk_idx]["neutral"]
            risk = min(1.0, max(0.0, 1.0 - entailment))

        detail = (
            f"response entailed by context with probability {entailment:.2f} "
            f"(contradiction {contradiction:.2f}, unsupported {neutral:.2f})"
        )
        return SubScore(name=self.name, risk=risk, detail=detail)

"""Firewall: the single entry point for hallucination checks."""

from __future__ import annotations

import asyncio
import time
import warnings
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from typing import cast

from pydantic import ValidationError

from halogaurd.core.config import Config, Mode
from halogaurd.core.exceptions import (
    ConfigError,
    HaloGuardError,
    InferenceTimeoutError,
    InputTooLargeError,
)
from halogaurd.core.result import (
    MODE_CONSISTENCY,
    MODE_ENTAILMENT,
    VERDICT_PASS,
    VERDICT_UNKNOWN,
    FirewallInput,
    FirewallResult,
)
from halogaurd.scorers.aggregator import Aggregator
from halogaurd.scorers.base import BaseScorer, SubScore
from halogaurd.scorers.consistency import ConsistencyScorer
from halogaurd.scorers.entailment import EntailmentScorer

_INFERENCE_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="halogaurd")


class Firewall:
    """Scores LLM responses for hallucination risk, fully locally.

    Fail-open by default: if scoring fails or times out, check() returns a
    result with verdict="UNKNOWN" and the error in reason. Set
    strict_mode=True to fail closed (raise instead).
    """

    def __init__(
        self,
        threshold: float = 0.7,
        block_threshold: float = 0.9,
        mode: str = "auto",
        timeout_s: float = 5.0,
        strict_mode: bool = False,
        max_input_chars: int = 100_000,
        strict_context: bool = False,
    ) -> None:
        try:
            self.config = Config(
                threshold=threshold,
                block_threshold=block_threshold,
                mode=cast(Mode, mode),
                timeout_s=timeout_s,
                strict_mode=strict_mode,
                max_input_chars=max_input_chars,
                strict_context=strict_context,
            )
        except ValidationError as exc:
            raise ConfigError(str(exc)) from exc
        self._aggregator = Aggregator(self.config.threshold, self.config.block_threshold)
        self._scorers = {
            MODE_ENTAILMENT: EntailmentScorer(),
            MODE_CONSISTENCY: ConsistencyScorer(),
        }

    def check(self, prompt: str, response: str, context: str | None = None) -> FirewallResult:
        """Score one LLM response for hallucination risk."""
        start = time.perf_counter()
        self._validate_inputs(prompt, response, context)
        mode, fell_back = self._resolve_mode(context)
        if not response.strip():
            return FirewallResult(
                score=0.0,
                verdict=VERDICT_PASS,
                reason="empty response contains no claims to check",
                mode_used=mode,
                latency_ms=(time.perf_counter() - start) * 1000.0,
            )
        scorer = self._scorers.get(mode)
        if scorer is None:
            raise HaloGuardError(f"mode '{mode}' is not implemented yet")
        try:
            subscore = self._run_with_timeout(scorer, prompt, response, context)
        except HaloGuardError as exc:
            if self.config.strict_mode:
                raise
            return self._unknown(mode, start, str(exc))
        except Exception as exc:
            if self.config.strict_mode:
                raise HaloGuardError(str(exc)) from exc
            return self._unknown(mode, start, str(exc))
        risk, verdict, reason = self._aggregator.combine([subscore])
        if fell_back:
            reason = f"empty context provided (fell back to consistency mode); {reason}"
        return FirewallResult(
            score=risk,
            verdict=verdict,
            reason=reason,
            mode_used=mode,
            latency_ms=(time.perf_counter() - start) * 1000.0,
        )

    async def acheck(
        self, prompt: str, response: str, context: str | None = None
    ) -> FirewallResult:
        """Async check(): offloads the blocking inference via asyncio.to_thread()."""
        return await asyncio.to_thread(self.check, prompt, response, context)

    def check_batch(self, items: Sequence[FirewallInput]) -> list[FirewallResult]:
        """Score many items, reusing the already-loaded model session."""
        return [self.check(item.prompt, item.response, item.context) for item in items]

    def _validate_inputs(self, prompt: str, response: str, context: str | None) -> None:
        if prompt is None or not isinstance(prompt, str):
            raise ConfigError("prompt must be a string")
        if response is None or not isinstance(response, str):
            raise ConfigError("response must be a string")
        if context is not None and not isinstance(context, str):
            raise ConfigError("context must be a string")
        if context is not None and not context.strip() and self.config.strict_context:
            raise ConfigError("context must be non-empty when strict_context=True")
        for name, value in (("prompt", prompt), ("response", response), ("context", context)):
            if value is not None and len(value) > self.config.max_input_chars:
                raise InputTooLargeError(
                    f"{name} is {len(value)} chars, exceeding the "
                    f"{self.config.max_input_chars} char cap"
                )

    def _resolve_mode(self, context: str | None) -> tuple[str, bool]:
        mode: str = self.config.mode
        has_context = bool(context and context.strip())
        fell_back = False

        if mode == "auto":
            if context is not None and not has_context:
                warnings.warn(
                    "empty context provided; falling back to consistency mode. "
                    "Set strict_context=True to raise ConfigError instead.",
                    UserWarning,
                    stacklevel=3,
                )
                mode = MODE_CONSISTENCY
                fell_back = True
            else:
                mode = MODE_ENTAILMENT if has_context else MODE_CONSISTENCY
        elif mode == MODE_ENTAILMENT and not has_context:
            raise ConfigError(
                "entailment mode requires non-empty context; "
                "use mode='auto' to fall back to consistency"
            )

        return mode, fell_back

    def _run_with_timeout(
        self, scorer: BaseScorer, prompt: str, response: str, context: str | None
    ) -> SubScore:
        scorer.ensure_loaded()
        future = _INFERENCE_EXECUTOR.submit(scorer.score, prompt, response, context)
        try:
            return future.result(timeout=self.config.timeout_s)
        except FutureTimeoutError as exc:
            future.cancel()
            raise InferenceTimeoutError(
                f"inference exceeded timeout_s={self.config.timeout_s}"
            ) from exc

    def _unknown(self, mode: str, start: float, detail: str) -> FirewallResult:
        return FirewallResult(
            score=0.0,
            verdict=VERDICT_UNKNOWN,
            reason=f"scoring failed (fail-open): {detail}",
            mode_used=mode,
            latency_ms=(time.perf_counter() - start) * 1000.0,
        )

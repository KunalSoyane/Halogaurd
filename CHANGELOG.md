# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.1] - 2026-12-06

### Renamed
- Package, import path, CLI command, and `python -m` entry point renamed from `haloguard` to `halogaurd`. `haloguard` remains published as a compatibility shim (`dependencies = ["halogaurd==0.2.1"]`) emitting a `DeprecationWarning`.

### Breaking
- Logger name changed from `haloguard` to `halogaurd`.

### Added
- Env-var alias: `HALOGAURD_MODEL_DIR` (takes precedence) alongside `HALOGUARD_MODEL_DIR`.
- Legacy model cache fallback: `ensure_model()` reuses checksum-verified artifacts in `user_cache_dir("haloguard")` before falling back to `user_cache_dir("halogaurd")`.
- CI `shim` job and two-stage `publish.yml` (`publish-halogaurd` followed by `publish-shim` after PyPI visibility check).

## [0.2.0] - 2026-12-06

### Added
- Disjoint evaluation suite expanded to 577 pairs split into calibration (100), tuning (75), held-out (300), and adversarial (102) sets. Automated zero-overlap unit test (`test_dataset_overlap.py`) asserts no pair appears in more than one split.
- 500-pair real-world HaluEval QA benchmark evaluation dataset (`tests/golden_dataset/halueval_500_pairs.jsonl`).
- `--gather-int8` flag in `scripts/export_onnx.py` for Gather-only INT8 dynamic quantization (260.4 MiB / 273.1 MB vs 541.7 MiB / 568.0 MB FP32), preserving 100% held-out recall and 99.67% FP32-verdict agreement.
- Analysis scripts for HaluEval investigation (`scripts/analyze_halueval.py`, `scripts/check_halueval.py`), held-out category breakdown (`scripts/analyze_held_out_categories.py`), long-context chunking evaluation (`scripts/analyze_long_context.py`, `scripts/analyze_long_context_full.py`), and isolated RSS measurements (`scripts/measure_rss_isolated.py`, `scripts/run_rss_all.py`, `scripts/run_rss_isolated_all.py`).
- `strict_context` parameter (default `False`) on `Firewall` and `Config`. When `False`, passing empty/whitespace context issues a `UserWarning` and falls back to consistency mode; when `True`, raises `ConfigError` immediately.
- `needs_model_update` pytest marker for gated tests that remain `xfail` until the improved model artifact is published to Hugging Face.

### Breaking
- None / invalid inputs: `Firewall.check()` now raises `ConfigError` on `None` or non-string `prompt`/`response`, or non-`None` non-string `context` during input validation (previously could raise `AttributeError`).
- Explicit entailment mode: `Firewall(mode="entailment").check()` with `context=None`, `""`, or whitespace now always raises `ConfigError`.
- Empty context file in CLI: `haloguard check --context <empty-file>` now exits with code `3` (`ConfigError`) instead of falling back to consistency mode.

### Changed
- Security: removed `HALOGUARD_SKIP_CHECKSUM` environment variable bypass; custom model directories via `HALOGUARD_MODEL_DIR` are now verified unconditionally against a local `manifest.json`.
- `mode="auto"` context handling: passing `context=None` selects consistency mode without warning (even when `strict_context=True`). Passing `context=""` or whitespace issues a `UserWarning` and falls back to consistency mode when `strict_context=False`, or raises `ConfigError` when `strict_context=True`.
- Long-context chunking & memory: `EntailmentScorer` splits contexts where `context + response > 450 tokens` into overlapping 3-sentence windows (`window=3, step=2`) and scores via max entailment; `predict_nli` batches chunks in windows capped at `MAX_CHUNK_BATCH = 8` to prevent peak RSS spikes on long documents.
- Packaging: excluded large model binaries, build artifacts, virtualenvs, and scratch directories from sdist in `pyproject.toml`. Fixed release notes extraction regex in `.github/workflows/publish.yml`.
- Python compatibility: Explicitly constrained to Python >=3.11 and `onnxruntime>=1.20`.
- `test_quantization_regression.py` rewritten: gated assertions check held-out recall >= 95 %, FP32-verdict agreement >= 97 % (against committed `tests/golden_dataset/fp32_held_out_verdicts.json`), and correct verdicts on idx 19/33/61. Marked `xfail(strict=True)` naming the pinned registry commit (`a7d7ad44cc...`).
- `test_claim_spanning_two_chunks` marked `xfail(strict=True)` documenting the known architectural limitation of windowed chunking without atomic claim decomposition.
- `test_long_context_chunking_handles_tail_facts` updated to use a context that actually exceeds the 450-token trigger threshold.

## [0.1.5] - 2026-08-25

### Changed
- Quantization strategy: switched to static uint8 quantization with graph preprocessing and calibration data, keeping golden-set verdicts identical to torch reference.
- Runtime inference uses `onnxruntime` + `tokenizers` only; `sentence-transformers` / torch moved to the optional `export` extra.

### Fixed
- Changed `VERDICT_BLOCK` CLI exit code from 2 to 4 to avoid collision with Typer's syntax error code.
- Added borderline calibration pairs to golden dataset.

## [0.1.4] - 2026-08-23

### Fixed
- Fixed UNKNOWN score footgun: fail-open score changed from 1.0 to 0.0 to prevent blocking legitimate traffic when scoring fails.
- Deduped model registry loading and fixed stale integration tests.

## [0.1.0] - 2026-08-20

### Added
- Initial scaffold: `src/haloguard/` layout with `core/` and `scorers/` subpackages.
- Exception hierarchy (`HaloGuardError`, `ModelLoadError`, `InputTooLargeError`, `InferenceTimeoutError`, `ConfigError`).
- `FirewallInput` / `FirewallResult` contract shared by SDK, CLI, and hooks.
- Golden dataset of 15 hand-labeled (context, response) pairs used to validate entailment scoring (`tests/golden_dataset/labeled_pairs.jsonl`).
- `Firewall.check()` / `acheck()` / `check_batch()` backed by ONNX Runtime (CPU), with fail-open/fail-closed behaviour, input size caps, and an inference timeout.
- Consistency mode: context-free scoring by cross-checking the response's own claims pairwise with the NLI model (batched inference).
- Typer CLI (`haloguard check`, `haloguard version`) with exit codes 0 PASS / 1 FLAG / 2 BLOCK / 3 internal error and `--json` output.
- Integrations: LangChain callback handler, LlamaIndex-style query hook, and raw client adapters (OpenAI / Anthropic / Ollama) via `guarded_call`.
- `models/` subpackage: pinned SHA256 manifest verified on every load, plus a local cache dir (`platformdirs`) with `HALOGUARD_MODEL_DIR` override.
- `scripts/export_onnx.py` to rebuild the ONNX artifact from the source model.
- GitHub Actions CI (lint, type-check, 3 OS x Python 3.9-3.12 test matrix, fresh-venv install smoke test, pip-audit) and PyPI trusted-publishing release workflow gated on version tags.

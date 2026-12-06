[![PyPI version](https://img.shields.io/pypi/v/halogaurd.svg)](https://pypi.org/project/halogaurd/)

[![Python](https://img.shields.io/pypi/pyversions/halogaurd.svg)](https://pypi.org/project/halogaurd/)

# Halogaurd

A local-first hallucination firewall for LLM applications. Halogaurd sits between an

LLM and the application consuming its output, scoring every response for hallucination

risk before it reaches a user. Everything runs on the caller's machine -- no prompt,

response, or context ever leaves the device.

> **Calibration & accuracy note:** On real-world HaluEval QA (`declarative` variant), DeBERTa-v3-small achieves AUROC `0.63–0.66` and accuracy `~58–62%` at the default `0.70` threshold. Treat verdicts as a weak signal and tune thresholds on your own data (5-fold group-CV optimal thresholds on HaluEval `declarative`: `0.4–0.8` for the shipped artifact, `0.05–0.2` for FP32/Gather-INT8).



## Scoring modes



- **Entailment mode** (RAG-style): scores whether the response is supported by supplied
  source context, using an NLI cross-encoder (`DeBERTa-v3-small`, ONNX, quantized).
  **Note:** Entailment mode ignores `prompt` and scores `(context, response)` directly.

- **Consistency mode** (no context): scores whether the response is internally

  consistent, cross-checking its own claims with the same NLI model.



Mode is selected automatically by input shape (`auto`), or set explicitly.



## Install

```bash
pip install halogaurd
```

> Formerly `haloguard`; `pip install haloguard` still works (compatibility shim).



The model downloads automatically on first use (~162 MiB / 170 MB total on disk: `153.7 MiB` / `161.2 MB` model + `8.2 MiB` / `8.6 MB` tokenizer, cached locally).
Isolated subprocess RSS and peak working set (`psutil` `peak_wset` on Windows 11, ORT 1.32.0):
- Shipped static uint8 QDQ (`153.7 MiB` / `161.2 MB`): `407.0 MiB` `peak_wset` (short input), `433.2–437.3 MiB` (22–59 chunked windows with `MAX_CHUNK_BATCH=8`), vs `800.8 MiB` unbatched at 59 windows.
- Gather-INT8 (`--gather-int8`, `260.4 MiB` / `273.1 MB`): `533.5 MiB` `peak_wset` (short input), `533.7–533.9 MiB` (22–59 chunked windows with `MAX_CHUNK_BATCH=8`), vs `687.9 MiB` unbatched at 59 windows.
- FP32-ORT (`--fp32`, `541.7 MiB` / `568.0 MB`): `723.4 MiB` RSS after short inference and `782.4 MiB` after 59-window batch-8 inference (`1073.4–1074.0 MiB` `peak_wset` during ORT session initialization).

> **Note on the shipped v0.1.5 artifact**: the current release uses a static uint8 QDQ artifact (`359 QuantizeLinear`, `467 DequantizeLinear`, `0 DynamicQuantizeLinear`, `0 MatMulInteger`; sha256=`7807b34fa3fc...`) whose verdicts vary by `onnxruntime` version: **74.19% recall** (115/155, 85.00% acc) on the 300-pair held-out set under `onnxruntime==1.32.0`, vs **72.90% recall** (113/155, 84.00% acc) under `onnxruntime==1.29.0` (and 78.71% / 122/155 under `onnxruntime==1.20.0`). Both `FP32-ORT` (98.33% acc, 100% recall) and `Gather-INT8` (98.67% acc, 100% recall) are invariant across ORT 1.29.0 and 1.32.0 (and Gather-INT8 passes all 3 gate tests at ORT 1.20.0).

To rebuild a local ONNX artifact and load it via `HALOGAURD_MODEL_DIR` (requires a git checkout, as `scripts/` is not included in the wheel; verified unconditionally against `manifest.json`; `HALOGUARD_MODEL_DIR` is also accepted):

```bash
git clone https://github.com/KunalSoyane/Halogaurd.git && cd Halogaurd
pip install ".[export]"
python scripts/export_onnx.py --gather-int8 --out ./local_model   # writes model_quantized.onnx + manifest.json
export HALOGAURD_MODEL_DIR=./local_model                           # PowerShell: $env:HALOGAURD_MODEL_DIR="./local_model"
```



## SDK quickstart



```python

from halogaurd import Firewall



fw = Firewall()  # threshold=0.7, block_threshold=0.9, mode="auto"



# Entailment mode: context supplied

result = fw.check(

    prompt="Where is the Eiffel Tower?",

    response="The Eiffel Tower is in Paris.",

    context="The Eiffel Tower is located in Paris and was completed in 1889.",

)

print(result.verdict, result.score, result.reason)



# Consistency mode: no context

result = fw.check(

    prompt="When is the meeting?",

    response="The meeting is on Tuesday. The meeting is on Friday.",

)

```



Every check returns a `FirewallResult`. Also available: `acheck()` (async),

`check_batch()` (many items over one loaded session).



## CLI



```bash

halogaurd check --prompt "..." --response "..."                 # consistency mode

halogaurd check --prompt "..." --response "..." --context FILE  # entailment mode

halogaurd check ... --json                                      # machine-readable

halogaurd version

```



Exit codes: `0` PASS / `1` FLAG / `4` BLOCK / `3` internal error (incl. UNKNOWN).



## Framework hooks



```python

# LangChain:  pip install "halogaurd[langchain]"

from halogaurd.integrations.langchain_handler import HaloGuardCallbackHandler



handler = HaloGuardCallbackHandler(context_provider=lambda _text: retrieved_context)



# LlamaIndex-style query responses (duck-typed, no hard dependency)

from halogaurd.integrations.llamaindex_handler import HaloGuardQueryHook



result = HaloGuardQueryHook().check_response(query_response)



# Any client SDK: adapt to generate(prompt) -> str, then score

from halogaurd.integrations.raw_wrappers import guarded_call, openai_generate



response, result = guarded_call(openai_generate(client), prompt, context=context)

```



## Verdicts



- `score` -- 0.0-1.0 hallucination risk (higher = more likely hallucinated)

- `verdict` -- `PASS` (risk < threshold), `FLAG` (threshold <= risk < block_threshold),

  `BLOCK` (risk >= block_threshold), `UNKNOWN` (scoring failed, fail-open)

- `reason`, `mode_used`, `latency_ms`



`UNKNOWN` is the fail-open verdict returned when scoring itself fails and

`strict_mode=False` (the default). Set `strict_mode=True` to fail closed instead.



## Honest limitations



HaloGuard is **defense-in-depth, not a guarantee**. An adversarially crafted response

can read as entailed/consistent to any NLI model while still being false. The measured

false-negative rate on the golden benchmark is the real accuracy statement; treat

HaloGuard as one layer in a safety stack, not the only one.



**HaluEval QA benchmark (n=500 paired rows, 250 `(context, prompt)` groups, threshold=0.70; source: [RUCAIBox/HaluEval](https://github.com/RUCAIBox/HaluEval), MIT License):**

- `declarative` (**primary variant** — lowercased question clause, no double period):
  - Shipped static uint8 QDQ: Accuracy 62.2% [57.9–66.3%], Recall 47.6% [41.5–53.8%], FPR 23.2% [18.4–28.8%], AUROC 0.6639 [0.6248–0.7020], Pairwise win rate 73.2% [67.4–78.3%]. 5-fold group-CV: OOF Acc 60.6% [56.3–64.8%], OOF F1 0.5593 [0.5113–0.6053].
  - FP32-ORT: Accuracy 58.4% [54.0–62.6%], Recall 51.6% [45.4–57.7%], FPR 34.8% [29.2–40.9%], AUROC 0.6329 [0.5940–0.6687], Pairwise win rate 69.6% [63.6–75.0%]. 5-fold group-CV: OOF Acc 58.8% [54.4–63.0%], OOF F1 0.6295 [0.5933–0.6596].
  - Gather-INT8: Accuracy 58.4% [54.0–62.6%], Recall 51.6% [45.4–57.7%], FPR 34.8% [29.2–40.9%], AUROC 0.6336 [0.5944–0.6697], Pairwise win rate 70.0% [64.1–75.3%]. 5-fold group-CV: OOF Acc 60.0% [55.7–64.2%], OOF F1 0.6212 [0.5815–0.6554].
  - Paired AUROC diff (`shipped - FP32-ORT`): `+0.0310` 95% CI `[+0.0017, +0.0631]`; (`gather-int8 - shipped`): `-0.0303` 95% CI `[-0.0613, -0.0011]`.
- `raw` (**format-confounded** — faithful answers are short phrases while hallucinated answers are full sentences):
  - FP32-ORT: Accuracy 43.4% [39.1–47.8%], Recall 72.0% [66.1–77.2%], FPR 85.2% [80.3–89.1%], AUROC 0.4927 [0.4431–0.5418], Pairwise win rate 49.6% [43.5–55.8%].
  - Shipped: Accuracy 46.0% [41.7–50.4%], AUROC 0.5130 [0.4621–0.5662], Pairwise win rate 53.2% [47.0–59.3%].
  - Gather-INT8: Accuracy 43.6% [39.3–48.0%], AUROC 0.4920 [0.4422–0.5407], Pairwise win rate 49.2% [43.1–55.4%].
- `full_sentence` (**format-confounded** — declarative template applied only to <=5-word answers):
  - FP32-ORT: Accuracy 66.2% [61.9–70.2%], AUROC 0.7260 [0.6832–0.7668], Pairwise win rate 74.4% [68.7–79.4%].
  - Shipped: Accuracy 68.6% [64.4–72.5%], AUROC 0.7493 [0.7078–0.7885], Pairwise win rate 76.8% [71.2–81.6%].
  - Gather-INT8: Accuracy 66.2% [61.9–70.2%], AUROC 0.7264 [0.6846–0.7667], Pairwise win rate 74.4% [68.7–79.4%].
- Root cause: HaluEval faithful answers are frequently short entity names (e.g. "October 1st", "Robert Zemeckis").
  DeBERTa-v3 NLI scores short fragments as neutral against full context sentences,
  producing false positives (neutral probability dominates 68.4%–82.3% of all false positives across models and variants).
- Label audit: in `halueval_500_pairs.jsonl`, labels appear wrong/ambiguous on `2/5` high-entailment FN lines (`8, 30, 38, 58, 76`) and `1/15` random rows (`seed=0`).
- Real-data accuracy across all models and variants remains < 70% and AUROC < 0.80.

**Synthetic test splits (held-out/adversarial/long-context) are REGRESSION TESTS** for internal scoring
consistency, not external accuracy benchmarks. They test the model's ability to detect known hallucination
patterns in controlled settings. Do not interpret their recall/accuracy numbers as real-world performance.

**Locally tested:** Windows 11 (Intel i5-1235U, Python 3.12.10, `onnxruntime` 1.20.0 / 1.29.0 / 1.32.0).  
**CI configured (not yet run):** GitHub Actions CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)) defines `lint` (`ruff`, `mypy`, `pip-audit` on `ubuntu-latest`), `test` (`[ubuntu-latest, macos-latest, windows-latest]` × Python `["3.11", "3.12"]`), `install-smoke`, and `gate-tests` (builds a local Gather-INT8 artifact with `manifest.json`).



## Migration from `haloguard`

- **Package & imports:** Replace `pip install haloguard` with `pip install halogaurd` and `from haloguard ...` with `from halogaurd ...` (public class names such as `HaloGuardError`, `HaloGuardCallbackHandler`, and `HaloGuardQueryHook` are unchanged). `haloguard` remains published as a deprecation shim.
- **CLI & module:** Use `halogaurd check` / `halogaurd version` or `python -m halogaurd`. `haloguard` / `python -m haloguard` forwards with a one-line deprecation notice on stderr.
- **Env var:** Prefer `HALOGAURD_MODEL_DIR` (`HALOGUARD_MODEL_DIR` is still accepted as a fallback).
- **Model cache:** New installs cache under `platformdirs.user_cache_dir("halogaurd")`; existing checksum-verified artifacts in `user_cache_dir("haloguard")` are reused automatically without re-downloading.
- **Logger:** The Python logger name is now `"halogaurd"`.
- **Extras:** Use `halogaurd[export]`, `halogaurd[langchain]`, `halogaurd[llamaindex]`, `halogaurd[dev]`.

## Development



```bash

pip install -e ".[dev]"

pytest tests -v        # unit tests + integration tests (uses HALOGAURD_MODEL_DIR or cached/HF model)

ruff check src tests scripts shim

mypy && mypy shim/src

```



Integration tests run real inference against `tests/golden_dataset/` (`labeled_pairs.jsonl`, `held_out_pairs.jsonl`, `adversarial_pairs.jsonl`). Gated quantization tests in `tests/integration/test_quantization_regression.py` are marked `xfail(strict=True)` until the Hugging Face registry pin updates; run with `--runxfail` against a local Gather-INT8 export via `HALOGAURD_MODEL_DIR`.



## License



MIT 


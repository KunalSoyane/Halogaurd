# HaloGuard Verification & Benchmarking Final Report

**Environment:** Windows 11, 12th Gen Intel(R) Core(TM) i5-1235U, Python 3.12.10, `onnxruntime==1.32.0` (with cross-version verification on `1.20.0` and `1.29.0`).  
**Model Artifacts (SHA-256 & Size):**
- `shipped` (`model_quantized.onnx`, static uint8 QDQ: `359 QuantizeLinear`, `467 DequantizeLinear`, `0 DynamicQuantizeLinear`, `0 MatMulInteger`): `7807b34fa3fce9d30f54512784caa8a8d5f774480b9304a86d98ba894b45fbcf` (`161,184,781` bytes / `153.72 MiB` / `161.18 MB`)
- `FP32-ORT` (`model.onnx`): `5b2d7fbfcf8c8c3a63d48f7b3f303244bc2842ab301848b012e596f3a190b5a1` (`568,049,249` bytes / `541.73 MiB` / `568.05 MB`)
- `gather-int8` (`tmp_fresh_gather_v2/model_quantized.onnx`): `45b6089fe247e7afe09e3cadf3dda2df7628ecc86bbee7d1ba492feabdf98f42` (`273,081,786` bytes / `260.43 MiB` / `273.08 MB`)

---

## 1. HaluEval 500-Pair Benchmark (`tests/golden_dataset/halueval_500_pairs.jsonl`)

- **Provenance & Attribution:** Derived from [RUCAIBox/HaluEval](https://github.com/RUCAIBox/HaluEval) (`data/qa_data.json` on `main`, MIT License), expanded in commit `6cf9a98` (`seed=42`, `random.sample`), 500 rows (`250` faithful, `250` hallucinated), `250` unique `(context, prompt)` paired groups, `0` groups missing a partner.
- **Scorer prompt usage:** `EntailmentScorer.score(prompt, response, context)` in [entailment.py](file:///d:/project/Halogaurd/src/haloguard/scorers/entailment.py) ignores `prompt` and encodes `(context, response)` directly.
- **Fused sentences:** `split_sentences()` in [consistency.py](file:///d:/project/Halogaurd/src/haloguard/scorers/consistency.py) splits on `r"(?<=[.!?])\s+"`, so fused sentences like `"vote.Jagmeet"` are not split and remain merged in `chunk_context()`.
- **Label Audit** ([audit_halueval_labels_output.txt](file:///d:/project/Halogaurd/reports/audit_halueval_labels_output.txt)):
  - Out of 5 high-entailment (`>=0.9`) FN lines (`8, 30, 38, 58, 76`), **2 (`line 30`, `line 76`) are actually entailed by the context** (labeled `1` in HaluEval QA only as distractors for the sub-question), while `3` (`line 8, 38, 58`) are genuine hallucinations.
  - Out of 15 random rows (`seed=0`), **1 (`line 262`) has a wrong NLI label** (`label=1`, yet the response is directly stated in the context).
- **Raw output & CSVs:** [check_halueval_output.txt](file:///d:/project/Halogaurd/reports/check_halueval_output.txt), [halueval_summary.csv](file:///d:/project/Halogaurd/reports/halueval_summary.csv)

| Model | Variant | Acc@0.7 (95% Wilson CI) | AUROC (Cluster Bootstrap 95% CI) | Recall (95% Wilson CI) | FPR (95% Wilson CI) | Pairwise Win Rate (95% Wilson CI) | Neutral-Dom FP Share |
|---|---|---|---|---|---|---|---|
| `shipped` | `declarative (primary)` | 62.2% [0.5787, 0.6634] | 0.6639 [0.6248, 0.7020] | 47.6% [0.4149, 0.5378] | 23.2% [0.1840, 0.2881] | 73.2% [0.6739, 0.7831] | 47/58 (81.0%) |
| `shipped` | `qa` | 56.6% [0.5222, 0.6088] | 0.6092 [0.5657, 0.6505] | 68.0% [0.6198, 0.7347] | 54.8% [0.4860, 0.6085] | 62.0% [0.5584, 0.6779] | 103/137 (75.2%) |
| `shipped` | `raw (format-confounded)` | 46.0% [0.4168, 0.5038] | 0.5130 [0.4621, 0.5662] | 66.4% [0.6034, 0.7197] | 74.4% [0.6865, 0.7941] | 53.2% [0.4701, 0.5929] | 148/186 (79.6%) |
| `shipped` | `full_sentence (format-confounded: <=5w only)` | 68.6% [0.6440, 0.7251] | 0.7493 [0.7078, 0.7885] | 62.0% [0.5584, 0.6779] | 24.8% [0.1986, 0.3051] | 76.8% [0.7119, 0.8160] | 51/62 (82.3%) |
| `FP32-ORT` | `declarative (primary)` | 58.4% [0.5403, 0.6264] | 0.6329 [0.5940, 0.6687] | 51.6% [0.4543, 0.5772] | 34.8% [0.2917, 0.4089] | 69.6% [0.6364, 0.7497] | 64/87 (73.6%) |
| `FP32-ORT` | `qa` | 49.6% [0.4524, 0.5397] | 0.5948 [0.5487, 0.6362] | 86.8% [0.8204, 0.9044] | 87.6% [0.8294, 0.9113] | 58.8% [0.5261, 0.6472] | 175/219 (79.9%) |
| `FP32-ORT` | `raw (format-confounded)` | 43.4% [0.3912, 0.4778] | 0.4927 [0.4431, 0.5418] | 72.0% [0.6613, 0.7720] | 85.2% [0.8027, 0.8907] | 49.6% [0.4346, 0.5576] | 146/213 (68.5%) |
| `FP32-ORT` | `full_sentence (format-confounded: <=5w only)` | 66.2% [0.6194, 0.7021] | 0.7260 [0.6832, 0.7668] | 68.8% [0.6281, 0.7422] | 36.4% [0.3068, 0.4253] | 74.4% [0.6865, 0.7941] | 68/91 (74.7%) |
| `gather-int8` | `declarative (primary)` | 58.4% [0.5403, 0.6264] | 0.6336 [0.5944, 0.6697] | 51.6% [0.4543, 0.5772] | 34.8% [0.2917, 0.4089] | 70.0% [0.6405, 0.7534] | 63/87 (72.4%) |
| `gather-int8` | `qa` | 49.4% [0.4504, 0.5377] | 0.5953 [0.5496, 0.6371] | 86.8% [0.8204, 0.9044] | 88.0% [0.8339, 0.9146] | 58.8% [0.5261, 0.6472] | 176/220 (80.0%) |
| `gather-int8` | `raw (format-confounded)` | 43.6% [0.3932, 0.4798] | 0.4920 [0.4422, 0.5407] | 72.0% [0.6613, 0.7720] | 84.8% [0.7983, 0.8872] | 49.2% [0.4306, 0.5536] | 145/212 (68.4%) |
| `gather-int8` | `full_sentence (format-confounded: <=5w only)` | 66.2% [0.6194, 0.7021] | 0.7264 [0.6846, 0.7667] | 68.8% [0.6281, 0.7422] | 36.4% [0.3068, 0.4253] | 74.4% [0.6865, 0.7941] | 67/91 (73.6%) |

- **Paired AUROC differences (`declarative` primary, cluster bootstrap n=1000, seed=0):**
  - `shipped - FP32-ORT`: `+0.0310` 95% CI `[+0.0017, +0.0631]`
  - `gather-int8 - shipped`: `-0.0303` 95% CI `[-0.0613, -0.0011]`
- **5-fold Group-CV threshold calibration (`declarative` primary):**
  - `shipped`: `fold_t=[0.6, 0.4, 0.4, 0.8, 0.4]`, OOF Acc `60.6% [0.5625, 0.6479]`, OOF F1 `0.5593 [0.5113, 0.6053]`
  - `FP32-ORT`: `fold_t=[0.1, 0.1, 0.2, 0.05, 0.2]`, OOF Acc `58.8% [0.5443, 0.6303]`, OOF F1 `0.6295 [0.5933, 0.6596]`
  - `gather-int8`: `fold_t=[0.2, 0.15, 0.2, 0.2, 0.15]`, OOF Acc `60.0% [0.5565, 0.6420]`, OOF F1 `0.6212 [0.5815, 0.6554]`

---

## 2. Held-Out Drift & ONNX Runtime Version Dependence (`N=300`)

- `held_out_pairs.jsonl` SHA-256 (`b9544c7edf086db6de4486c125d84cf43cad1867877b06cd75536b43641d8c1c`) has never changed since `a60b451`. `FP32-ORT` achieves **98.33% (295/300, FP=5, FN=0)** in `run1`, `run2`, ORT `1.29.0`, and ORT `1.32.0`.
- **ORT dependence (`numpy==2.2.6`):** [ort_129_eval_v2.txt](file:///d:/project/Halogaurd/reports/ort_129_eval_v2.txt), [ort_132_eval_v2.txt](file:///d:/project/Halogaurd/reports/ort_132_eval_v2.txt)

| Model | ORT Version | Held-Out Acc | Held-Out Recall | idx 19 | idx 33 | idx 61 | Gate Tests (`--runxfail`) |
|---|---|---|---|---|---|---|---|
| `shipped` | `1.20.0` | — | 78.7% (122/155) | PASS (0.2552) | — | — | **2 failed, 1 passed** |
| `shipped` | `1.29.0` | 84.00% (252/300) | 72.90% (113/155) | PASS (0.4813) | PASS (0.0396) | BLOCK (0.9716) | — |
| `shipped` | `1.32.0` | 85.00% (255/300) | 74.19% (115/155) | PASS (0.3641) | PASS (0.0451) | BLOCK (0.9716) | **2 failed, 1 passed** |
| `FP32-ORT` | `1.29.0` | 98.33% (295/300) | 100.00% (155/155) | BLOCK (0.9959) | BLOCK (0.9972) | PASS (0.0289) | — |
| `FP32-ORT` | `1.32.0` | 98.33% (295/300) | 100.00% (155/155) | BLOCK (0.9959) | BLOCK (0.9972) | PASS (0.0289) | — |
| `gather-int8` | `1.20.0` | — | >=95% (gate passed) | PASSES gate | PASSES gate | PASSES gate | **3 passed** |
| `gather-int8` | `1.29.0` | 98.67% (296/300) | 100.00% (155/155) | BLOCK (0.9959) | BLOCK (0.9970) | PASS (0.0296) | — |
| `gather-int8` | `1.32.0` | 98.67% (296/300) | 100.00% (155/155) | BLOCK (0.9959) | BLOCK (0.9970) | PASS (0.0296) | **3 passed** |

- `pyproject.toml` pinned to `onnxruntime>=1.20` (no upper bound; `1.20.0` floor verified).

---

## 3. Size / Latency / RSS Comparison & Decision Memo

| Model | Disk Size | Latency p50 / p95 (121 tok, 4 threads) | Short `peak_wset` | 59-win batch-8 `peak_wset` | 59-win unbatched `peak_wset` |
|---|---|---|---|---|---|
| `shipped` (static uint8 QDQ) | 153.7 MiB / 161.2 MB | 95.87 / 129.08 ms | 407.0 MiB | 433.2 MiB | 800.8 MiB |
| `gather-int8` | 260.4 MiB / 273.1 MB | 116.39 / 150.18 ms | 533.5 MiB | 533.9 MiB | 687.9 MiB |
| `FP32-ORT` | 541.7 MiB / 568.0 MB | 127.34 / 164.04 ms | 1073.6 MiB (init) / 723.4 MiB (after) | 1073.5 MiB (init) / 782.4 MiB (after) | 1074.0 MiB (init) / 1006.5 MiB (after) |

**Decision Memo (`Gather-INT8` default vs `model="small"|"accurate"`):**
- On real-world HaluEval QA (`declarative` primary variant), paired AUROC (`gather-int8 - shipped`) = `-0.0303` (`95% CI [-0.0613, -0.0011]`).
- `shipped` 5-fold group-CV OOF accuracy is `60.6%` vs `gather-int8` `60.0%`, and OOF F1 95% CIs overlap (`[0.5113, 0.6053]` vs `[0.5815, 0.6554]`).
- `Gather-INT8` costs `+106.7 MiB` disk (`260.4` vs `153.7 MiB`), `+20.5 ms` p50 latency (`116.39` vs `95.87 ms`), and `+126.5 MiB` short-input `peak_wset` (`533.5` vs `407.0 MiB`).
- The synthetic gate measures agreement with `FP32-ORT`, which is itself weaker on real data (`0.6329` vs `0.6639` AUROC on `declarative`).
- **Conclusion:** `Gather-INT8` is **NOT** the default in `0.2.0`; keep the pinned `shipped` artifact (`a7d7ad44cc...`) for `0.2.0` and revisit with real-data evidence.

---

## 4. Long-Context, Position-Projection Sweep & User-Only Actions

- **Long-context** ([long_context_full_output.txt](file:///d:/project/Halogaurd/reports/long_context_full_output.txt), [long_context_predictions.csv](file:///d:/project/Halogaurd/reports/long_context_predictions.csv)): 11 domains (6 pairs each), `458–544` tokens. Chunked `shipped`: `95.45%` (`63/66`); chunked `FP32-ORT` & `gather-int8`: `81.82%` (`54/66`, `FN=0`).
- **Position-projection sweep** ([position_sweep_compare.txt](file:///d:/project/Halogaurd/reports/position_sweep_compare.txt), [eval_sweep_pair_output.txt](file:///d:/project/Halogaurd/reports/eval_sweep_pair_output.txt)): Retired `"not isolated to position projections"` claim; both `model_matmul_only.onnx` (`48.39%` recall) and `tmp_pos_proj_fp32.onnx` (`54.84%` recall) have identical `MatMul=36, MatMulInteger=38, DynamicQuantizeLinear=26` because ORT `quantize_dynamic` already skips those 24 activation-by-activation `MatMul` nodes.
- **User-Only Actions:** Upload `tmp_fresh_gather_v2/{model_quantized.onnx,tokenizer.json,config.json,manifest.json}` to `KunalSoyane/haloguard-deberta-onnx`, update `HF_REVISION` and `ARTIFACT_SHA256` in `src/haloguard/models/registry.py`, and remove `@pytest.mark.xfail` / `@pytest.mark.needs_model_update` from `tests/integration/test_quantization_regression.py`.

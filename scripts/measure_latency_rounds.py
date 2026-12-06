"""Measure per-call latency across 5 randomized rounds x 3 models in isolated subprocesses.

Saves every individual call latency to reports/latency_rounds.csv and computes p50/p95 from the CSV.
Fixes intra_op_num_threads=4, inter_op_num_threads=1, discards 20 warmup calls, and logs power plan.
"""
from __future__ import annotations

import csv
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).parent))
from _report_header import print_report_header

CACHE_DIR = Path("C:/Users/Kunal/AppData/Local/haloguard/haloguard/Cache/models/nli-deberta-v3-small")
MODELS: dict[str, Path] = {
    "FP32-ORT": CACHE_DIR / "model.onnx",
    "shipped": CACHE_DIR / "model_quantized.onnx",
    "gather-int8": Path("tmp_fresh_gather_v2/model_quantized.onnx"),
}

INTRA_OP_THREADS = 4
INTER_OP_THREADS = 1
WARMUP_CALLS = 20
MEASURED_CALLS = 200
NUM_ROUNDS = 5

FIXED_CONTEXT = (
    "The James Webb Space Telescope (JWST) is a space telescope designed primarily to conduct "
    "infrared astronomy. As the largest optical telescope in space, its high resolution and "
    "sensitivity allow it to view objects too old, distant, or faint for the Hubble Space "
    "Telescope. It was launched on December 25, 2021, on an Ariane 5 rocket from Kourou, "
    "French Guiana, and arrived at the Sun-Earth L2 Lagrange point in January 2022. "
    "Its primary mirror consists of 18 hexagonal mirror segments made of gold-plated beryllium."
)
FIXED_RESPONSE = "The James Webb Space Telescope launched in December 2021 on an Ariane 5 rocket."

PROBE_CODE = """
import json, time, numpy as np, onnxruntime as ort
from tokenizers import Tokenizer

tok = Tokenizer.from_file(r"{tok_path}")
opts = ort.SessionOptions()
opts.intra_op_num_threads = {intra}
opts.inter_op_num_threads = {inter}
sess = ort.InferenceSession(r"{model_path}", sess_options=opts, providers=["CPUExecutionProvider"])

enc = tok.encode({ctx_repr}, {resp_repr})
ids = np.array([enc.ids[:512]], dtype=np.int64)
mask = np.array([enc.attention_mask[:512]], dtype=np.int64)

for _ in range({warmup}):
    sess.run(None, {{"input_ids": ids, "attention_mask": mask}})

times = []
for _ in range({calls}):
    t0 = time.perf_counter()
    sess.run(None, {{"input_ids": ids, "attention_mask": mask}})
    times.append((time.perf_counter() - t0) * 1000.0)

print(json.dumps(times))
"""


def main() -> None:
    print_report_header(MODELS)

    power_info = subprocess.check_output(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            "powercfg /getactivescheme; (Get-CimInstance Win32_Battery | Select-Object BatteryStatus, EstimatedChargeRemaining | Format-List | Out-String).Trim()",
        ],
        text=True,
    ).strip()

    tok = Tokenizer.from_file(str(CACHE_DIR / "tokenizer.json"))
    enc = tok.encode(FIXED_CONTEXT, FIXED_RESPONSE)
    print("\n--- LATENCY BENCHMARK CONFIG ---")
    print(f"intra_op_num_threads: {INTRA_OP_THREADS}")
    print(f"inter_op_num_threads: {INTER_OP_THREADS}")
    print(f"warmup_calls (discarded): {WARMUP_CALLS}")
    print(f"measured_calls_per_round: {MEASURED_CALLS}")
    print(f"num_rounds: {NUM_ROUNDS} (randomized order per round, seed=0)")
    print(f"input_token_count: {len(enc.ids)}")
    print(f"input_context:  {FIXED_CONTEXT!r}")
    print(f"input_response: {FIXED_RESPONSE!r}")
    print(f"power_status:\n{power_info}")

    rng = random.Random(0)
    out_csv = Path("reports/latency_rounds.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    csv_rows: list[dict[str, object]] = []

    model_names = list(MODELS.keys())
    for r_idx in range(1, NUM_ROUNDS + 1):
        order = model_names[:]
        rng.shuffle(order)
        print(f"\nRound {r_idx} order: {order}")
        for pos, m_name in enumerate(order):
            code = PROBE_CODE.format(
                tok_path=str(CACHE_DIR / "tokenizer.json"),
                intra=INTRA_OP_THREADS,
                inter=INTER_OP_THREADS,
                model_path=str(MODELS[m_name]),
                ctx_repr=repr(FIXED_CONTEXT),
                resp_repr=repr(FIXED_RESPONSE),
                warmup=WARMUP_CALLS,
                calls=MEASURED_CALLS,
            )
            raw = subprocess.check_output([sys.executable, "-c", code], text=True).strip()
            import json

            times: list[float] = json.loads(raw)
            for c_idx, t_ms in enumerate(times):
                csv_rows.append({
                    "round": r_idx,
                    "order_pos": pos,
                    "model": m_name,
                    "call_idx": c_idx,
                    "latency_ms": f"{t_ms:.4f}",
                })
            p50 = float(np.percentile(times, 50))
            p95 = float(np.percentile(times, 95))
            print(f"  {m_name:<12} | p50={p50:6.2f} ms | p95={p95:6.2f} ms")

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["round", "order_pos", "model", "call_idx", "latency_ms"])
        writer.writeheader()
        writer.writerows(csv_rows)

    print(f"\nSaved {len(csv_rows)} rows to {out_csv}")
    print("\n--- POOLED SUMMARY FROM CSV (N=1000 calls per model) ---")
    for m_name in model_names:
        vals = [float(r["latency_ms"]) for r in csv_rows if r["model"] == m_name]
        p50 = float(np.percentile(vals, 50))
        p95 = float(np.percentile(vals, 95))
        mean = float(np.mean(vals))
        print(f"  {m_name:<12} | n={len(vals)} | p50={p50:6.2f} ms | p95={p95:6.2f} ms | mean={mean:6.2f} ms")


if __name__ == "__main__":
    main()

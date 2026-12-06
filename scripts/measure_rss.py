"""Measure real peak RSS (MB) for HaloGuard model load and inference.

Outputs three numbers:
  baseline_rss_mb  - RSS before any HaloGuard import
  after_load_mb    - RSS after model loaded (Firewall instantiated + ensure_loaded)
  peak_during_mb   - peak RSS measured at 1ms intervals across 20 inference calls
"""
from __future__ import annotations

import os
import threading
import time

import psutil

proc = psutil.Process(os.getpid())


def _rss_mb() -> float:
    return proc.memory_info().rss / (1024 * 1024)


baseline = _rss_mb()
print(f"baseline_rss_mb: {baseline:.1f}", flush=True)

# Now import and load the model
from halogaurd import Firewall  # noqa: E402

fw = Firewall(mode="entailment")
fw._scorers["entailment"].ensure_loaded()

after_load = _rss_mb()
print(f"after_load_mb: {after_load:.1f}", flush=True)
print(f"model_load_delta_mb: {after_load - baseline:.1f}", flush=True)

# Peak monitoring during inference
peak_rss: list[float] = []
stop_event = threading.Event()

CONTEXT = (
    "The Eiffel Tower is located in Paris and was completed in 1889. "
    "It was designed by Gustave Eiffel. It stands 330 metres tall."
)
PROMPT = "Where is the Eiffel Tower?"
RESPONSE = "The Eiffel Tower is in Paris, France."


def _monitor():
    while not stop_event.is_set():
        peak_rss.append(_rss_mb())
        time.sleep(0.001)


monitor_thread = threading.Thread(target=_monitor, daemon=True)
monitor_thread.start()

latencies_ms: list[float] = []
for _ in range(20):
    t0 = time.perf_counter()
    fw.check(PROMPT, RESPONSE, context=CONTEXT)
    latencies_ms.append((time.perf_counter() - t0) * 1000)

stop_event.set()
monitor_thread.join()

latencies_ms.sort()
p50 = latencies_ms[len(latencies_ms) // 2]
p95 = latencies_ms[int(len(latencies_ms) * 0.95)]

peak = max(peak_rss) if peak_rss else after_load
print(f"peak_rss_mb: {peak:.1f}", flush=True)
print(f"peak_delta_from_baseline_mb: {peak - baseline:.1f}", flush=True)
print(f"latency_p50_ms: {p50:.1f}", flush=True)
print(f"latency_p95_ms: {p95:.1f}", flush=True)

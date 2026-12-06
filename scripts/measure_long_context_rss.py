"""Measure cold start and peak RSS on a real long-context chunked case (>1500 tokens)."""
import os
import sys
import time
from pathlib import Path

import psutil

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

proc = psutil.Process(os.getpid())
initial_rss = proc.memory_info().rss / (1024 * 1024)

# Create 1500+ token context
sentences = [
    f"Sentence {i}: This is detailed historical context about section {i} of the documented material."
    for i in range(120)
]
context = " ".join(sentences)
response = "This is a factual statement about section 45 of the documented material."

from haloguard import Firewall

t0 = time.perf_counter()
fw = Firewall(mode="entailment")
post_init_rss = proc.memory_info().rss / (1024 * 1024)

res = fw.check("Long context check", response, context=context)
inference_time = (time.perf_counter() - t0) * 1000.0
peak_rss = proc.memory_info().rss / (1024 * 1024)

print(f"Initial RSS: {initial_rss:.1f} MB")
print(f"Post-Init RSS: {post_init_rss:.1f} MB")
print(f"Peak RSS (long-context chunked): {peak_rss:.1f} MB")
print(f"Inference Time: {inference_time:.1f} ms")
print(f"Context word count: {len(context.split())} words")
print(f"Verdict: {res.verdict}, Score: {res.score:.4f}")

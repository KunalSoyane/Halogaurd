"""Fan out measure_rss_isolated.py across all model candidates in fresh subprocesses.

Usage:
    python scripts/run_rss_all.py

Each model is loaded in a fresh subprocess so measurements are independent.
"""
from __future__ import annotations

import platform
import subprocess
import sys
from pathlib import Path

try:
    from platformdirs import user_cache_dir
    CACHE_DIR = Path(user_cache_dir("haloguard")) / "models" / "nli-deberta-v3-small"
except ImportError:
    CACHE_DIR = Path.home() / ".cache" / "haloguard" / "models" / "nli-deberta-v3-small"

SCRIPT = Path(__file__).parent / "measure_rss_isolated.py"

MODELS = [
    ("FP32-ORT",         CACHE_DIR, "model.onnx"),
    ("Shipped-INT8",     CACHE_DIR, "model_quantized.onnx"),
    ("Gather-INT8",      CACHE_DIR, "model_gather_int8.onnx"),
]

MODES = [
    ("short", 8),
    ("long", 8),
    ("long", 1),  # no batch cap
]


def run_one(model_name: str, model_dir: Path, onnx_file: str, mode: str, chunk_batch: int) -> str:
    """Run measure_rss_isolated.py in a fresh subprocess, temporarily renaming the onnx file."""
    # We pass model_dir but measure_rss_isolated looks for model_quantized.onnx or model.onnx
    # For variants with non-standard names (gather_int8), we need to point to the right dir
    # Solution: create a tmp dir with symlink/copy - too complex; instead pass the parent dir
    # and the script already handles 'model_quantized.onnx' vs 'model.onnx'.
    # For gather_int8: it's not named model_quantized.onnx; we can't rename in production.
    # We'll use a temp directory with a copy.
    import shutil
    import tempfile

    actual_path = model_dir / onnx_file
    if not actual_path.exists():
        return f"MODEL={model_name}  MODE={mode}  CHUNK_BATCH={chunk_batch}  SKIP: file not found ({actual_path})"

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        # Copy the onnx file as model_quantized.onnx so the loader finds it
        shutil.copy2(actual_path, tmp / "model_quantized.onnx")

        result = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--model-dir", str(tmp),
                "--mode", mode,
                "--chunk-batch", str(chunk_batch),
                "--model-name", model_name,
            ],
            capture_output=True,
            text=True,
        )
        output = result.stdout.strip()
        if result.returncode != 0:
            return f"MODEL={model_name}  MODE={mode}  ERROR: {result.stderr[:200]}"
        return output


def main() -> None:
    print("=" * 70)
    print("PEAK RSS MEASUREMENT (per-model, isolated subprocesses)")
    print("=" * 70)
    print(f"Python:   {sys.version}")
    print(f"Platform: {platform.platform()}")
    print(f"Cache dir: {CACHE_DIR}")
    print()
    print(f"{'Model':<18} {'Mode':<6} {'Batch':>6} {'Size MB':>8} {'RSS Before':>11} {'RSS After':>10} {'Peak RSS':>9}")
    print("-" * 75)

    for model_name, model_dir, onnx_file in MODELS:
        for mode, chunk_batch in MODES:
            if mode == "short" and chunk_batch != 8:
                continue  # Only one mode=short run per model
            line = run_one(model_name, model_dir, onnx_file, mode, chunk_batch)
            # Parse and pretty-print
            if "SKIP:" in line or "ERROR:" in line:
                print(f"  {line}")
                continue
            parts = dict(kv.split("=", 1) for kv in line.split("  ") if "=" in kv)
            size = parts.get("SIZE_MB", "?")
            before = parts.get("RSS_BEFORE", "?")
            after = parts.get("RSS_AFTER", "?")
            peak = parts.get("PEAK_RSS", "?")
            print(
                f"  {model_name:<16} {mode:<6} {chunk_batch:>6} {size:>8} {before:>11} {after:>10} {peak:>9}"
            )

    print()
    print("Note: RSS_BEFORE = baseline at start of process (Python + ort overhead).")
    print("      RSS_AFTER  = after inference. PEAK_RSS uses psutil USS (unique set size).")
    print("      Each model is in a fresh subprocess; no cross-model contamination.")
    print()
    print("README claim should use RSS_AFTER - RSS_BEFORE as the net model memory.")


if __name__ == "__main__":
    main()

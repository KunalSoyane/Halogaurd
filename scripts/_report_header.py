"""Shared report header printer for HaloGuard evaluation scripts."""
from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def print_report_header(model_paths: dict[str, Path] | None = None) -> None:
    print("=" * 90)
    print("REPORT HEADER")
    print("=" * 90)
    git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    git_status = subprocess.check_output(["git", "status", "--short"], text=True).strip()
    print(f"git rev-parse HEAD: {git_head}")
    print(f"git status:         {git_status if git_status else 'CLEAN'}")
    print(f"python --version:   {sys.version.replace(chr(10), ' ')}")

    cpu = subprocess.check_output(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            "(Get-CimInstance Win32_Processor | Select-Object -ExpandProperty Name) -join '; '",
        ],
        text=True,
    ).strip()
    print(f"CPU:                {cpu}")

    print("\n--- pip show onnxruntime numpy ---")
    pip_show = subprocess.check_output(
        [sys.executable, "-m", "pip", "show", "onnxruntime", "numpy"], text=True
    ).strip()
    print(pip_show)

    print("\n--- pip freeze ---")
    pip_freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True).strip()
    print(pip_freeze)

    print("\n--- tests/golden_dataset/ sha256 ---")
    ds_dir = Path("tests/golden_dataset")
    for p in sorted(ds_dir.iterdir()):
        if p.is_file():
            print(f"  {sha256_file(p)}  {p.as_posix()}")

    if model_paths:
        print("\n--- model artifacts sha256 ---")
        for name, mpath in model_paths.items():
            if mpath.exists():
                sz = mpath.stat().st_size
                print(f"  {sha256_file(mpath)}  {name} ({mpath}, {sz:,} bytes)")
            else:
                print(f"  MISSING  {name} ({mpath})")
    print("=" * 90)

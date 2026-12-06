"""Tests for the `haloguard` compatibility shim."""

from __future__ import annotations

import importlib
import importlib.util
import subprocess
import sys
import warnings
from pathlib import Path
from unittest import mock

SHIM_SRC = Path(__file__).resolve().parents[2] / "shim" / "src"


def _ensure_shim_on_path() -> None:
    if str(SHIM_SRC) not in sys.path:
        sys.path.insert(0, str(SHIM_SRC))


def test_shim_aliasing_identity_isinstance_mock_find_spec_and_attrs() -> None:
    _ensure_shim_on_path()

    import halogaurd.core.firewall as real_fw

    orig_name = real_fw.__name__
    orig_spec = real_fw.__spec__

    # Fresh import of haloguard emits DeprecationWarning once
    for key in [k for k in list(sys.modules) if k == "haloguard" or k.startswith("haloguard.")]:
        del sys.modules[key]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        import haloguard.core.firewall as shim_fw

        import haloguard

    assert any(issubclass(w.category, DeprecationWarning) for w in caught)
    assert haloguard.__version__ == importlib.import_module("halogaurd").__version__
    assert set(haloguard.__all__) == set(importlib.import_module("halogaurd").__all__)

    # 1. Identity across both names
    assert shim_fw.Firewall is real_fw.Firewall

    # 2. isinstance across both names
    inst = shim_fw.Firewall()
    assert isinstance(inst, real_fw.Firewall)
    assert isinstance(real_fw.Firewall(), shim_fw.Firewall)

    # 3. mock.patch("haloguard.core.firewall.<attr>") patches the real module
    with mock.patch("haloguard.core.firewall.MODE_ENTAILMENT", "patched_mode"):
        assert real_fw.MODE_ENTAILMENT == "patched_mode"

    # 4. find_spec resolves submodules
    assert importlib.util.find_spec("haloguard.integrations.langchain_handler") is not None
    assert importlib.util.find_spec("haloguard.models.registry") is not None

    # 5. real module __name__ and __spec__ are unchanged
    assert real_fw.__name__ == orig_name == "halogaurd.core.firewall"
    assert real_fw.__spec__ is orig_spec


def test_shim_cli_forwards_version_with_stderr_deprecation() -> None:
    _ensure_shim_on_path()
    env = {"PYTHONPATH": f"{SHIM_SRC}{os.pathsep}{Path(__file__).resolve().parents[2] / 'src'}"}
    import os

    full_env = {**os.environ, **env}
    proc_shim = subprocess.run(
        [sys.executable, "-m", "haloguard", "version"],
        capture_output=True,
        text=True,
        env=full_env,
        timeout=30,
    )
    proc_real = subprocess.run(
        [sys.executable, "-m", "halogaurd", "version"],
        capture_output=True,
        text=True,
        env=full_env,
        timeout=30,
    )
    assert proc_shim.returncode == proc_real.returncode == 0
    assert proc_shim.stdout == proc_real.stdout
    assert "deprecated" in proc_shim.stderr.lower()
    assert len([ln for ln in proc_shim.stderr.strip().splitlines() if ln.strip()]) == 1

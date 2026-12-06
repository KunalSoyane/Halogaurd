from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from halogaurd.core.exceptions import ModelLoadError
from halogaurd.models import ensure_model
from halogaurd.models.loader import model_dir
from halogaurd.models.registry import ARTIFACT_SHA256


def test_model_dir_env_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HALOGUARD_MODEL_DIR", str(tmp_path))
    assert model_dir() == tmp_path


def test_missing_artifacts_raise(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HALOGUARD_MODEL_DIR", str(tmp_path))

    # Force the registry to act as if no HF repo is pinned, triggering local export error
    monkeypatch.setattr("halogaurd.models.registry.HF_REPO", None)

    with pytest.raises(ModelLoadError, match="export_onnx"):
        ensure_model()


def test_checksum_mismatch_raises(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Tampered file must raise ModelLoadError even with HALOGUARD_MODEL_DIR set."""
    monkeypatch.setenv("HALOGUARD_MODEL_DIR", str(tmp_path))
    for name in ARTIFACT_SHA256:
        (tmp_path / name).write_bytes(b"tampered")
    with pytest.raises(ModelLoadError, match="checksum mismatch"):
        ensure_model()


def test_no_env_bypass_for_checksum(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """HALOGUARD_SKIP_CHECKSUM must NOT be a recognized env var – tampering always fails."""
    monkeypatch.setenv("HALOGUARD_MODEL_DIR", str(tmp_path))
    # Setting any value of HALOGUARD_SKIP_CHECKSUM must NOT suppress the check.
    monkeypatch.setenv("HALOGUARD_SKIP_CHECKSUM", "1")
    for name in ARTIFACT_SHA256:
        (tmp_path / name).write_bytes(b"tampered")
    # The env var is no longer honoured; tampered files must still raise.
    with pytest.raises(ModelLoadError, match="checksum mismatch"):
        ensure_model()


def _write_correct_manifest(directory: Path, contents: dict[str, bytes]) -> None:
    """Write a manifest.json whose shas match the given file contents."""
    manifest = {}
    for name, data in contents.items():
        sha = hashlib.sha256(data).hexdigest()
        manifest[name] = sha
    (directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def test_local_manifest_valid(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """With a correct local manifest, ensure_model() passes even if registry sha differs."""
    monkeypatch.setenv("HALOGUARD_MODEL_DIR", str(tmp_path))

    file_data: dict[str, bytes] = {}
    for name in ARTIFACT_SHA256:
        data = b"synthetic-artifact-" + name.encode()
        (tmp_path / name).write_bytes(data)
        file_data[name] = data

    _write_correct_manifest(tmp_path, file_data)

    # Registry checksums won't match (we wrote synthetic bytes), but local manifest should.
    # The loader must succeed.
    result = ensure_model()
    assert result.model == tmp_path / "model_quantized.onnx"


def test_local_manifest_tampered_file_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Even with a local manifest, if the file is tampered after manifest was written → raise."""
    monkeypatch.setenv("HALOGUARD_MODEL_DIR", str(tmp_path))

    # Write correct files & manifest
    file_data: dict[str, bytes] = {}
    for name in ARTIFACT_SHA256:
        data = b"good-data-" + name.encode()
        (tmp_path / name).write_bytes(data)
        file_data[name] = data
    _write_correct_manifest(tmp_path, file_data)

    # Now tamper one file after manifest was written
    first_name = next(iter(ARTIFACT_SHA256))
    (tmp_path / first_name).write_bytes(b"tampered-after-manifest")

    with pytest.raises(ModelLoadError, match="checksum mismatch"):
        ensure_model()


def test_halogaurd_env_wins_over_legacy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    new_dir = tmp_path / "new"
    old_dir = tmp_path / "old"
    monkeypatch.setenv("HALOGAURD_MODEL_DIR", str(new_dir))
    monkeypatch.setenv("HALOGUARD_MODEL_DIR", str(old_dir))
    assert model_dir() == new_dir


def test_legacy_cache_dir_used_without_download(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("HALOGAURD_MODEL_DIR", raising=False)
    monkeypatch.delenv("HALOGUARD_MODEL_DIR", raising=False)
    monkeypatch.setattr("platformdirs.user_cache_dir", lambda app: str(tmp_path / app))

    from halogaurd.models import registry

    legacy_dir = tmp_path / "haloguard" / registry.CACHE_SUBDIR
    legacy_dir.mkdir(parents=True)
    fake_shas: dict[str, str] = {}
    for name in ARTIFACT_SHA256:
        data = f"verified-{name}".encode()
        (legacy_dir / name).write_bytes(data)
        fake_shas[name] = hashlib.sha256(data).hexdigest()

    monkeypatch.setattr(registry, "ARTIFACT_SHA256", fake_shas)
    monkeypatch.setattr(
        "halogaurd.models.loader._download",
        lambda _d: pytest.fail("should not download when legacy cache has verified artifacts"),
    )

    result = ensure_model()
    assert result.model.parent == legacy_dir


def test_tampered_legacy_cache_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("HALOGAURD_MODEL_DIR", raising=False)
    monkeypatch.delenv("HALOGUARD_MODEL_DIR", raising=False)
    monkeypatch.setattr("platformdirs.user_cache_dir", lambda app: str(tmp_path / app))

    from halogaurd.models import registry

    legacy_dir = tmp_path / "haloguard" / registry.CACHE_SUBDIR
    legacy_dir.mkdir(parents=True)
    for name in ARTIFACT_SHA256:
        (legacy_dir / name).write_bytes(b"tampered-legacy")

    with pytest.raises(ModelLoadError, match="checksum mismatch"):
        ensure_model()


def test_logger_name_is_halogaurd() -> None:
    from halogaurd.models import loader

    assert loader.logger.name == "halogaurd"

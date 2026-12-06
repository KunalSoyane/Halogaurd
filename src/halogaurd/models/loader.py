"""Locate, download, and checksum-verify model artifacts."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path

from halogaurd.core.exceptions import ModelLoadError
from halogaurd.models import registry

logger = logging.getLogger("halogaurd")


@dataclass(frozen=True)
class ModelPaths:
    model: Path
    tokenizer: Path
    config: Path


def _env_model_dir() -> str | None:
    return os.environ.get("HALOGAURD_MODEL_DIR") or os.environ.get("HALOGUARD_MODEL_DIR")


def model_dir() -> Path:
    override = _env_model_dir()
    if override:
        return Path(override)
    from platformdirs import user_cache_dir

    legacy = Path(user_cache_dir("haloguard")) / registry.CACHE_SUBDIR
    if all((legacy / name).is_file() for name in registry.ARTIFACT_SHA256):
        logger.debug("using legacy model cache directory: %s", legacy)
        return legacy
    return Path(user_cache_dir("halogaurd")) / registry.CACHE_SUBDIR


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(directory: Path) -> None:
    if registry.HF_REPO is None or registry.HF_REVISION is None:
        raise ModelLoadError(
            "model artifacts not found and no pinned HF release is configured yet; "
            f"run 'python scripts/export_onnx.py' to build them into {directory}"
        )
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ModelLoadError("huggingface_hub is required to download model artifacts") from exc
    for name in registry.ARTIFACT_SHA256:
        try:
            hf_hub_download(
                repo_id=registry.HF_REPO,
                filename=name,
                revision=registry.HF_REVISION,
                local_dir=directory,
            )
        except Exception as exc:
            raise ModelLoadError(
                f"failed to download '{name}' from {registry.HF_REPO}: {exc}"
            ) from exc


def _load_manifest(directory: Path) -> dict[str, str] | None:
    """Load a local manifest.json if it exists in *directory*.

    Returns a dict mapping filename → sha256, or None if no manifest found.
    """
    manifest_path = directory / "manifest.json"
    if manifest_path.is_file():
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {str(k): str(v) for k, v in data.items()}
        except (json.JSONDecodeError, OSError):
            pass
    return None


def ensure_model() -> ModelPaths:
    """Return verified artifact paths, downloading on first use if needed.

    SHA256 is verified on every load.  When HALOGUARD_MODEL_DIR is set and the
    directory contains a *manifest.json* written by export_onnx.py, checksums
    are verified against that local manifest.  Otherwise the pinned registry
    checksums (registry.ARTIFACT_SHA256) are used.

    There is intentionally no env-var bypass for the integrity check.
    """
    directory = model_dir()
    missing = [name for name in registry.ARTIFACT_SHA256 if not (directory / name).is_file()]
    if missing:
        _download(directory)

    # Determine the expected checksums: local manifest takes priority when
    # HALOGUARD_MODEL_DIR points to a directory with a manifest.json (e.g. a
    # freshly-built artifact in CI), otherwise fall back to the pinned registry.
    local_manifest = _load_manifest(directory) if _env_model_dir() else None
    expected_sums: dict[str, str] = (
        local_manifest if local_manifest is not None else registry.ARTIFACT_SHA256
    )

    for name in registry.ARTIFACT_SHA256:
        path = directory / name
        if not path.is_file():
            raise ModelLoadError(f"model artifact missing after download: {path}")
        expected = expected_sums.get(name)
        if expected is None:
            # name not listed in local manifest – fall back to registry pin
            expected = registry.ARTIFACT_SHA256.get(name)
        if expected is None:
            raise ModelLoadError(f"no expected checksum for {name}")
        actual = _sha256(path)
        if actual != expected:
            raise ModelLoadError(
                f"checksum mismatch for {path}: expected {expected}, got {actual}"
            )

    return ModelPaths(
        model=directory / registry.INFERENCE_ARTIFACT,
        tokenizer=directory / "tokenizer.json",
        config=directory / "config.json",
    )

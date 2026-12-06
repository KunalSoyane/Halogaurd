"""HaloGuard: a local-first hallucination firewall for LLM applications."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from halogaurd.core.config import Config
from halogaurd.core.exceptions import (
    ConfigError,
    HaloGuardError,
    InferenceTimeoutError,
    InputTooLargeError,
    ModelLoadError,
)
from halogaurd.core.firewall import Firewall
from halogaurd.core.result import FirewallInput, FirewallResult

try:
    __version__ = version("halogaurd")
except PackageNotFoundError:
    __version__ = "unknown"

__all__ = [
    "Config",
    "ConfigError",
    "Firewall",
    "FirewallInput",
    "FirewallResult",
    "HaloGuardError",
    "InferenceTimeoutError",
    "InputTooLargeError",
    "ModelLoadError",
    "__version__",
]

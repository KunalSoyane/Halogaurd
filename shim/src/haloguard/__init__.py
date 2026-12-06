"""Compatibility shim: `haloguard` has been renamed to `halogaurd`."""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import sys
import types
import warnings
from typing import Any

import halogaurd as _real

_WARNED = False


def _emit_deprecation() -> None:
    global _WARNED
    if not _WARNED:
        _WARNED = True
        warnings.warn(
            "The 'haloguard' package has been renamed to 'halogaurd'; "
            "install and import 'halogaurd' instead.",
            DeprecationWarning,
            stacklevel=3,
        )


warnings.warn(
    "The 'haloguard' package has been renamed to 'halogaurd'; "
    "install and import 'halogaurd' instead.",
    DeprecationWarning,
    stacklevel=2,
)
_WARNED = True


class _AliasLoader(importlib.abc.Loader):
    def __init__(self, real_name: str) -> None:
        self.real_name = real_name
        self._saved: tuple[str, Any, str | None, Any] | None = None

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> types.ModuleType:
        mod = importlib.import_module(self.real_name)
        self._saved = (
            mod.__name__,
            mod.__spec__,
            getattr(mod, "__package__", None),
            getattr(mod, "__loader__", None),
        )
        return mod

    def exec_module(self, module: types.ModuleType) -> None:
        if self._saved is not None:
            orig_name, orig_spec, orig_pkg, orig_loader = self._saved
            module.__name__ = orig_name
            module.__spec__ = orig_spec
            module.__package__ = orig_pkg
            module.__loader__ = orig_loader


class _HaloguardAliasFinder(importlib.abc.MetaPathFinder):
    def find_spec(
        self,
        fullname: str,
        path: Any = None,
        target: types.ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        if not fullname.startswith("haloguard."):
            return None
        if fullname in ("haloguard.__main__", "haloguard._cli"):
            return None
        real_name = "halogaurd." + fullname[len("haloguard.") :]
        real_spec = importlib.util.find_spec(real_name)
        if real_spec is None:
            return None
        is_pkg = real_spec.submodule_search_locations is not None
        spec = importlib.machinery.ModuleSpec(
            name=fullname,
            loader=_AliasLoader(real_name),
            origin=real_spec.origin,
            is_package=is_pkg,
        )
        if is_pkg:
            spec.submodule_search_locations = list(real_spec.submodule_search_locations or [])
        return spec


if not any(isinstance(f, _HaloguardAliasFinder) for f in sys.meta_path):
    sys.meta_path.insert(0, _HaloguardAliasFinder())

__all__ = list(_real.__all__)
__version__ = _real.__version__


def __getattr__(name: str) -> Any:
    return getattr(_real, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_real)))

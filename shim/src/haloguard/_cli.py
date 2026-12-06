"""CLI forwarding entry point for the deprecated `haloguard` command."""

from __future__ import annotations

import sys
import warnings

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    from halogaurd.cli.commands import app


def main() -> None:
    print(
        "DeprecationWarning: 'haloguard' CLI is deprecated; use 'halogaurd' instead.",
        file=sys.stderr,
    )
    app()

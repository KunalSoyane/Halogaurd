"""CLI entry points. Exit codes: 0 PASS / 1 FLAG / 4 BLOCK / 3 internal error."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import typer

from halogaurd import __version__
from halogaurd.core.exceptions import HaloGuardError
from halogaurd.core.firewall import Firewall
from halogaurd.core.result import (
    VERDICT_BLOCK,
    VERDICT_FLAG,
    VERDICT_PASS,
    VERDICT_UNKNOWN,
)
from halogaurd.models import registry

app = typer.Typer(
    add_completion=False,
    help="HaloGuard: local-first hallucination firewall for LLM applications.",
)

# BUG FIX: Changed VERDICT_BLOCK from 2 to 4 to avoid clashing with Typer's syntax error code (2)
_EXIT_CODES = {VERDICT_PASS: 0, VERDICT_FLAG: 1, VERDICT_BLOCK: 4, VERDICT_UNKNOWN: 3}


@app.command()
def check(
    prompt: str = typer.Option(..., "--prompt", "-p", help="The prompt sent to the LLM"),
    response: str = typer.Option(..., "--response", "-r", help="The LLM output to check"),
    context: Path | None = typer.Option(
        None,
        "--context",
        "-c",
        help="Path to source context; presence selects entailment mode",
        exists=True,
        readable=True,
    ),
    threshold: float = typer.Option(0.7, help="PASS/FLAG boundary"),
    block_threshold: float = typer.Option(0.9, help="FLAG/BLOCK boundary"),
    strict: bool = typer.Option(False, "--strict", help="Fail closed on scoring errors"),
    json_output: bool = typer.Option(False, "--json", help="Machine-readable JSON on stdout"),
) -> None:
    """Score one LLM response for hallucination risk."""

    # BUG FIX: Explicitly read context to a string in memory
    context_data = ""
    if context:
        with open(context, encoding="utf-8") as f:
            context_data = f.read()
        if not context_data.strip():
            err_msg = (
                f"context file '{context}' is empty; entailment mode requires non-empty context"
            )
            if json_output:
                typer.echo(json.dumps({"error": err_msg}))
            else:
                typer.echo(f"error: {err_msg}", err=True)
            raise typer.Exit(3)

    try:
        firewall = Firewall(
            threshold=threshold, block_threshold=block_threshold, strict_mode=strict
        )
        # Pass the extracted string (or None) into the check method
        result = firewall.check(prompt, response, context_data if context_data else None)
    except HaloGuardError as exc:
        if json_output:
            typer.echo(json.dumps({"error": str(exc)}))
        else:
            typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(3) from exc

    if json_output:
        typer.echo(json.dumps(asdict(result)))
    else:
        typer.echo(f"{result.verdict} score={result.score:.4f} mode={result.mode_used}")
        typer.echo(result.reason, err=True)

    raise typer.Exit(_EXIT_CODES[result.verdict])


@app.command()
def version() -> None:
    """Print package version and pinned model identity."""
    typer.echo(f"halogaurd {__version__}")
    typer.echo(f"source model: {registry.SOURCE_MODEL}")
    typer.echo(f"inference artifact: {registry.INFERENCE_ARTIFACT}")
    if registry.HF_REPO and registry.HF_REVISION:
        typer.echo(f"model revision: {registry.HF_REPO}@{registry.HF_REVISION}")
    else:
        typer.echo("model revision: local export (no pinned HF release yet)")


if __name__ == "__main__":
    app()

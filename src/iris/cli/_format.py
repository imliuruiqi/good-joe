"""Dual-mode CLI presentation: Rich human output on TTY, strict JSON on pipes / `--json`."""

from __future__ import annotations

import contextlib
import json
import sys
from collections.abc import Iterator
from typing import Any

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from iris.core.errors import IrisError
from iris.core.types import ActionResult, StepRecord, TaskResult

_stdout_console = Console()
_stderr_console = Console(stderr=True)


def should_use_json(*, json_output: bool = False) -> bool:
    """Return True when stdout should be pure machine-readable JSON.

    Automatically enables JSON mode when `--json` is passed OR stdout is piped/captured
    (e.g. external AI agents, scripts, `jq`, or `CliRunner` tests).
    """
    return json_output or not sys.stdout.isatty()


def emit_json(payload: Any, *, indent: int | None = None) -> None:
    """Write strict UTF-8 JSON to stdout."""
    typer.echo(json.dumps(payload, indent=indent, ensure_ascii=False))


@contextlib.contextmanager
def live_status(message: str, *, json_output: bool = False) -> Iterator[None]:
    """Show a non-blocking Rich spinner on stderr during TTY runs so the CLI never looks hung."""
    if should_use_json(json_output=json_output) or not sys.stderr.isatty():
        yield
        return
    with _stderr_console.status(f"[cyan]{message}[/cyan]", spinner="dots"):
        yield


def _error_hint(exc: Exception) -> str | None:
    msg = str(exc).lower()
    if "adb" in msg and ("timed out" in msg or "5037" in msg):
        return (
            "Tip: Port 5037 may be occupied. Retry with `--adb-port 5038` "
            "or `IRIS_ADB_SERVER_PORT=5038`."
        )
    if "molmopoint" in msg or "localhost:8000" in msg:
        return (
            "Tip: Start the local server with `uv run iris serve-molmo` "
            "or switch via `--grounder-kind openai`."
        )
    if "vision model required" in msg:
        return "Tip: Pass `--vision google:gemini-3.8-flash` or set `IRIS_VISION_MODEL` in `.env`."
    return None


@contextlib.contextmanager
def cli_guard(*, exit_code: int = 1, json_output: bool = False) -> Iterator[None]:
    """Catch `IrisError` and emit either clean JSON or a Rich error panel with recovery tips."""
    try:
        yield
    except IrisError as exc:
        hint = _error_hint(exc)
        if should_use_json(json_output=json_output):
            typer.echo(f"Error: {exc}", err=True)
        else:
            body = f"[bold red]{exc}[/bold red]"
            if hint:
                body += f"\n\n[dim]{hint}[/dim]"
            _stderr_console.print(Panel(body, title="Iris Error", border_style="red"))
        raise typer.Exit(code=exit_code) from exc


def render_doctor(payload: dict[str, Any], *, json_output: bool = False) -> None:
    if should_use_json(json_output=json_output):
        emit_json(payload, indent=2)
        return

    display = payload.get("display", {})
    table = Table(title="Iris Environment Diagnostics", show_header=True, header_style="bold cyan")
    table.add_column("Component", style="bold")
    table.add_column("Status / Value")

    driver_str = str(payload.get("driver", "auto"))
    if payload.get("capture_backend"):
        driver_str += f" (capture: {payload['capture_backend']})"
    table.add_row("Driver", driver_str)
    table.add_row(
        "Display",
        f"{display.get('name')} — {display.get('width')}×{display.get('height')} "
        f"(scale {display.get('scale_factor')}x)",
    )
    reachable = payload.get("grounder_reachable")
    status_badge = "[green]ONLINE[/green]" if reachable else "[yellow]UNREACHABLE[/yellow]"
    table.add_row(
        f"Grounder ({payload.get('grounder_kind')})",
        f"{status_badge}  {payload.get('grounder_url')}",
    )
    if "adb_devices" in payload:
        devs = payload["adb_devices"]
        dev_text = (
            ", ".join(f"{d['serial']} ({d['state']})" for d in devs)
            if devs
            else "[yellow]none detected[/yellow]"
        )
        table.add_row("ADB Devices", dev_text)

    _stdout_console.print(table)


def render_action_result(result: ActionResult, *, json_output: bool = False) -> None:
    if should_use_json(json_output=json_output):
        typer.echo(result.model_dump_json())
        return

    badge = "[bold green]OK[/bold green]" if result.succeeded else "[bold red]FAIL[/bold red]"
    dry_tag = " [yellow](dry-run)[/yellow]" if result.details.get("dry_run") else ""
    parts = [f"{badge} [bold]{result.kind}[/bold]{dry_tag}"]
    if result.target:
        parts.append(f"target=[cyan]{result.target!r}[/cyan]")
    if result.point:
        parts.append(f"pt=({result.point.x:.3f}, {result.point.y:.3f})")
    if result.screen_changed is not None:
        ch = "[green]changed[/green]" if result.screen_changed else "[yellow]no-change[/yellow]"
        parts.append(ch)
    parts.append(f"[dim]{result.latency_ms:.0f}ms[/dim]")
    _stdout_console.print("  ".join(parts))


def log_live_step(step: StepRecord, *, json_output: bool = False) -> None:
    """Emit a single concise live progress line to stderr as each `act()` step finishes."""
    if should_use_json(json_output=json_output) or not sys.stderr.isatty():
        return
    res = step.result
    icon = "[green]✓[/green]" if res.succeeded else "[red]✗[/red]"
    target = f" {res.target!r}" if res.target else ""
    tok = f", {step.usage.total_tokens} tok" if step.usage else ""
    ms = f"{step.timings.total_ms:.0f}ms" if step.timings else f"{res.latency_ms:.0f}ms"
    _stderr_console.print(
        f"  {icon} Step {step.step_index}: [bold]{res.kind}[/bold]{target} [dim]({ms}{tok})[/dim]"
    )


def render_task_result(result: TaskResult, *, json_output: bool = False) -> None:
    if should_use_json(json_output=json_output):
        typer.echo(result.model_dump_json())
        return

    style = "green" if result.succeeded else "red"
    title = "Task Succeeded" if result.succeeded else "Task Failed"
    usage = result.total_usage
    body = (
        f"[bold]Goal:[/bold] {result.goal}\n"
        f"[bold]Summary:[/bold] {result.summary}\n"
        f"[bold]Steps:[/bold] {len(result.steps)}  ·  "
        f"[bold]Time:[/bold] {result.total_latency_ms / 1000.0:.2f}s  ·  "
        f"[bold]Tokens:[/bold] {usage.total_tokens:,} "
        f"(in {usage.input_tokens:,} / out {usage.output_tokens:,}, "
        f"thoughts {usage.thoughts_tokens:,})"
    )
    _stdout_console.print(Panel(body, title=title, border_style=style))


def render_trace_list(items: list[dict[str, Any]], *, json_output: bool = False) -> None:
    if should_use_json(json_output=json_output):
        emit_json(items, indent=2)
        return

    if not items:
        _stdout_console.print("[yellow]No trace runs found.[/yellow]")
        return

    table = Table(title="Iris Trace Runs", show_header=True, header_style="bold cyan")
    table.add_column("Run", style="bold")
    table.add_column("Steps", justify="right")
    table.add_column("Latency", justify="right")
    table.add_column("Tokens", justify="right")
    table.add_column("Avg Drift", justify="right")

    for item in items:
        s = item.get("summary", {})
        run_name = str(item.get("run_dir", "")).split("\\")[-1].split("/")[-1]
        steps = f"{s.get('succeeded_steps', 0)}/{s.get('total_steps', 0)}"
        lat_s = f"{float(s.get('total_latency_ms', 0.0)) / 1000.0:.1f}s"
        toks = f"{int(s.get('total_tokens', 0)):,}"
        drift = s.get("avg_drift_px")
        drift_str = f"{drift:.1f}px" if isinstance(drift, (int, float)) else "-"
        table.add_row(run_name, steps, lat_s, toks, drift_str)

    _stdout_console.print(table)

"""CLI subcommands for inspecting and serving Iris Trace Viewer reports."""

from __future__ import annotations

import webbrowser
from pathlib import Path
from typing import Annotated, Any

import typer
from dotenv import load_dotenv

from iris.cli._format import cli_guard, emit_json, render_trace_list
from iris.core.config import IrisConfig
from iris.core.errors import IrisError
from iris.trace.server import serve_traces
from iris.trace.viewer import (
    generate_markdown_summary,
    generate_trace_report,
    list_trace_runs,
    load_trace_events,
    summarize_trace,
)

trace_app = typer.Typer(
    name="trace",
    help="Inspect and open interactive HTML trace reports.",
    no_args_is_help=True,
)

TraceDirOpt = Annotated[
    Path | None,
    typer.Option("--trace-dir", help="Visual trace output dir (default: IRIS_TRACE_DIR)."),
]
JsonOpt = Annotated[
    bool,
    typer.Option("--json", help="Emit strict machine-readable JSON output."),
]


def _load_config() -> IrisConfig:
    load_dotenv(Path.cwd() / ".env")
    return IrisConfig()


def _resolve_trace_target(
    target_path: Path | None, trace_root: Path | None
) -> tuple[Path, Path | None]:
    """Resolve CLI input to `(server_root, selected_run_dir_or_None)`."""
    if target_path is not None:
        if not target_path.exists():
            raise IrisError(f"Trace path does not exist: {target_path}")
        resolved = target_path.resolve()
        if resolved.is_file():
            run_dir = resolved.parent
            return run_dir.parent, run_dir
        if (resolved / "trace.jsonl").exists():
            return resolved.parent, resolved
        return resolved, None

    cfg = _load_config()
    root = (trace_root or cfg.trace_dir or cfg.trace.output_dir).resolve()
    if not root.exists():
        raise IrisError(f"No trace runs found under {root}")
    candidates = [p for p in root.iterdir() if p.is_dir() and (p / "trace.jsonl").exists()]
    if not candidates:
        return root, None
    latest = max(candidates, key=lambda p: (p / "trace.jsonl").stat().st_mtime)
    return root, latest


@trace_app.command("list")
def trace_list(trace_dir: TraceDirOpt = None, json_output: JsonOpt = False) -> None:
    """List recorded trace runs with step count, latency, token usage, and drift KPIs."""
    with cli_guard(json_output=json_output):
        cfg = _load_config()
        root = trace_dir or cfg.trace_dir or cfg.trace.output_dir
        runs = list_trace_runs(root)
        items = [{"run_dir": r["run_dir"], "summary": r["summary"]} for r in runs]
        render_trace_list(items, json_output=json_output)


@trace_app.command("view")
def trace_view(
    run_dir: Annotated[
        Path | None,
        typer.Argument(
            help="Trace run dir, root traces folder, trace.jsonl, or report.html (default: latest)."
        ),
    ] = None,
    trace_dir: TraceDirOpt = None,
    no_open: Annotated[
        bool,
        typer.Option(
            "--no-open",
            help="Generate report.html and summary.md without starting a server or browser.",
        ),
    ] = False,
    serve: Annotated[
        bool,
        typer.Option(
            "--serve/--no-serve",
            help="Serve traces over local HTTP with Trace Hub & multi-run switching.",
        ),
    ] = True,
    open_index: Annotated[
        bool,
        typer.Option(
            "--index",
            help="Open the Trace Hub root page (/) instead of jumping straight to the latest run.",
        ),
    ] = False,
    allow_index: Annotated[
        bool,
        typer.Option(
            "--allow-index/--no-allow-index",
            help="Allow listing available runs on GET / and GET /api/runs (default: enabled).",
        ),
    ] = True,
    port: Annotated[
        int,
        typer.Option(
            "--port",
            "-p",
            help="Preferred local HTTP port for the Trace Viewer (auto-falls back if busy).",
        ),
    ] = 9323,
) -> None:
    """Build and open the interactive HTML Trace Viewer, Trace Hub, and `summary.md`."""
    with cli_guard():
        server_root, target_run = _resolve_trace_target(run_dir, trace_dir)
        report_path: Path | None = None
        summary_path: Path | None = None
        summary: dict[str, Any] | None = None
        if target_run is not None:
            report_path = generate_trace_report(target_run)
            summary_path = generate_markdown_summary(target_run)
            summary = summarize_trace(load_trace_events(target_run))

        if no_open:
            if target_run is not None:
                emit_json(
                    {
                        "report": str(report_path),
                        "summary_md": str(summary_path),
                        "summary": summary,
                    },
                    indent=2,
                )
            else:
                runs = list_trace_runs(server_root)
                emit_json(
                    {"trace_root": str(server_root), "run_count": len(runs)},
                    indent=2,
                )
            return
        if not serve:
            if report_path is not None:
                webbrowser.open(report_path.resolve().as_uri())
                emit_json(
                    {
                        "report": str(report_path),
                        "summary_md": str(summary_path),
                        "summary": summary,
                    },
                    indent=2,
                )
                return
            raise IrisError(
                f"No single trace run found under {server_root}; omit --no-serve to open the Hub."
            )
        initial_run = None if (open_index or target_run is None) else target_run.name
        server, viewer_url = serve_traces(
            server_root,
            initial_run=initial_run,
            port=port,
            open_browser=True,
            allow_index=allow_index,
        )
        typer.echo(f"Serving Iris Trace Viewer at {viewer_url}")
        if summary_path is not None:
            typer.echo(f"Summary Markdown: {summary_path}")
        typer.echo("Press Ctrl+C to stop.")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            typer.echo("\nTrace Viewer stopped.")
        finally:
            server.server_close()

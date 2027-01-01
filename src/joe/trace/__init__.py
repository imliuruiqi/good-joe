"""Tracing implementations, interactive HTML report viewer, Hub, and local trace server."""

from joe.trace.local import LocalArtifactTracer, annotate_screenshot, make_run_name
from joe.trace.noop import NoOpTracer
from joe.trace.server import serve_traces, start_trace_server
from joe.trace.viewer import (
    build_report_payload,
    generate_markdown_summary,
    generate_trace_report,
    list_trace_runs,
    load_trace_events,
    render_index_page,
    render_viewer_shell,
    summarize_trace,
)

__all__ = [
    "LocalArtifactTracer",
    "NoOpTracer",
    "annotate_screenshot",
    "build_report_payload",
    "generate_markdown_summary",
    "generate_trace_report",
    "list_trace_runs",
    "load_trace_events",
    "make_run_name",
    "render_index_page",
    "render_viewer_shell",
    "serve_traces",
    "start_trace_server",
    "summarize_trace",
]

"""Lightweight stdlib HTTP server for Playwright-style multi-run Iris trace viewing."""

from __future__ import annotations

import json
import mimetypes
import os
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote, urlparse

from iris.trace.viewer import (
    build_report_payload,
    list_trace_runs,
    render_index_page,
    render_viewer_shell,
)

_DEFAULT_PORT = 9323
_IMMUTABLE_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp"})


class _IrisTraceHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows, SO_REUSEADDR permits two servers to bind the same active port silently.
    allow_reuse_address = os.name != "nt"


def _build_handler(trace_root: Path, *, allow_index: bool = True) -> type[BaseHTTPRequestHandler]:
    resolved_root = trace_root.resolve()

    class IrisTraceHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            # Silence default stderr request logs to keep CLI output crisp.
            return

        def _send_bytes(
            self,
            status: HTTPStatus,
            body: bytes,
            content_type: str,
            *,
            cache_control: str = "no-store",
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            try:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", cache_control)
                if extra_headers:
                    for key, val in extra_headers.items():
                        self.send_header(key, val)
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                return

        def _send_json(self, status: HTTPStatus, payload: Any) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send_bytes(status, body, "application/json; charset=utf-8")

        def _handle_api_runs(self) -> None:
            if not allow_index:
                self._send_json(
                    HTTPStatus.FORBIDDEN,
                    {"error": "Directory indexing is disabled", "allow_index": False},
                )
                return
            runs = list_trace_runs(resolved_root)
            self._send_json(HTTPStatus.OK, {"runs": runs, "allow_index": True})

        def _handle_api_run(self, raw_name: str) -> None:
            name = unquote(raw_name)
            if (
                not name
                or "\x00" in name
                or "/" in name
                or "\\" in name
                or name in (".", "..")
            ):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid run name"})
                return
            try:
                candidate = (resolved_root / name).resolve()
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid run path"})
                return
            if not candidate.is_relative_to(resolved_root) or candidate == resolved_root:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid run path"})
                return
            if not candidate.is_dir() or not (candidate / "trace.jsonl").exists():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Run not found: {name}"})
                return
            try:
                payload = build_report_payload(candidate)
            except Exception as exc:
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": f"Failed to parse trace: {exc}"},
                )
                return
            self._send_json(HTTPStatus.OK, payload)

        def _handle_root(self) -> None:
            html_page = render_index_page(resolved_root, allow_index=allow_index)
            self._send_bytes(
                HTTPStatus.OK,
                html_page.encode("utf-8"),
                "text/html; charset=utf-8",
            )

        def _handle_viewer_shell(self) -> None:
            html_page = render_viewer_shell()
            self._send_bytes(
                HTTPStatus.OK,
                html_page.encode("utf-8"),
                "text/html; charset=utf-8",
            )

        def _handle_static(self, rel_path: str) -> None:
            decoded = unquote(rel_path).lstrip("/")
            if "\x00" in decoded:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid path"})
                return
            if not decoded:
                self._handle_root()
                return
            try:
                target = (resolved_root / decoded).resolve()
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid path"})
                return
            if not target.is_relative_to(resolved_root):
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Access denied"})
                return
            if target.is_dir():
                report_file = target / "report.html"
                if report_file.is_file():
                    target = report_file
                else:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                    return
            if not target.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return
            suffix = target.suffix.lower()
            mime_type, _ = mimetypes.guess_type(target.name)
            if suffix == ".md":
                content_type = "text/markdown; charset=utf-8"
            elif suffix == ".jsonl":
                content_type = "application/x-ndjson; charset=utf-8"
            elif mime_type == "text/html":
                content_type = "text/html; charset=utf-8"
            elif mime_type:
                content_type = mime_type
            else:
                content_type = "application/octet-stream"
            cache_control = (
                "private, max-age=300" if suffix in _IMMUTABLE_IMAGE_SUFFIXES else "no-store"
            )
            self._send_bytes(
                HTTPStatus.OK,
                target.read_bytes(),
                content_type,
                cache_control=cache_control,
            )

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            if path == "/favicon.ico":
                self.send_response(HTTPStatus.NO_CONTENT)
                self.end_headers()
                return
            if path == "/_viewer":
                self._handle_viewer_shell()
                return
            if path == "/api/runs":
                self._handle_api_runs()
                return
            if path.startswith("/api/run/"):
                self._handle_api_run(path[len("/api/run/") :])
                return
            if path == "/":
                self._handle_root()
                return
            self._handle_static(path)

    return IrisTraceHandler


def start_trace_server(
    trace_root: Path | str,
    *,
    host: str = "127.0.0.1",
    port: int = _DEFAULT_PORT,
    allow_index: bool = True,
) -> tuple[ThreadingHTTPServer, int]:
    """Bind and return a `(ThreadingHTTPServer, bound_port)` serving `trace_root`.

    If `port` is already in use (and non-zero), automatically falls back to an ephemeral port.
    """
    root = Path(trace_root)
    handler = _build_handler(root, allow_index=allow_index)
    try:
        server = _IrisTraceHTTPServer((host, port), handler)
    except OSError:
        if port == 0:
            raise
        server = _IrisTraceHTTPServer((host, 0), handler)
    bound_port = int(server.server_address[1])
    return server, bound_port


def serve_traces(
    trace_root: Path | str,
    *,
    initial_run: str | None = None,
    host: str = "127.0.0.1",
    port: int = _DEFAULT_PORT,
    open_browser: bool = True,
    allow_index: bool = True,
) -> tuple[ThreadingHTTPServer, str]:
    """Start the trace viewer server and return `(server, viewer_url)`."""
    server, bound_port = start_trace_server(
        trace_root, host=host, port=port, allow_index=allow_index
    )
    if initial_run:
        url = f"http://{host}:{bound_port}/{quote(initial_run, safe='')}/report.html"
    else:
        url = f"http://{host}:{bound_port}/"
    if open_browser:
        webbrowser.open(url)
    return server, url

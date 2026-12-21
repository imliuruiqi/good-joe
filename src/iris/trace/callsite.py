"""Lightweight user-callsite capture & invocation context propagation for Iris traces."""

from __future__ import annotations

import contextlib
import contextvars
import itertools
import linecache
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from types import FrameType
from typing import Any

from iris.core.types import SourceLine, SourceLocation

_INVOCATION_COUNTER = itertools.count(1)
_IRIS_SRC_ROOT = Path(__file__).resolve().parents[1]
_SKIP_MODULE_PREFIXES: tuple[str, ...] = (
    "iris.",
    "asyncio.",
    "concurrent.",
    "contextlib",
    "threading",
    "importlib",
    "functools",
)


@dataclass(frozen=True, slots=True)
class CallContext:
    """Propagates top-level user API invocation metadata into nested trace events."""

    invocation_id: str
    api: str
    goal: str | None = None
    source: SourceLocation | None = None
    call_args: dict[str, Any] = field(default_factory=dict)


_ACTIVE_CALL: contextvars.ContextVar[CallContext | None] = contextvars.ContextVar(
    "iris_active_call_context",
    default=None,
)


def next_invocation_id() -> str:
    """Return a monotonically increasing invocation ID (`call_0001`, `call_0002`, ...)."""
    return f"call_{next(_INVOCATION_COUNTER):04d}"


def get_active_call_context() -> CallContext | None:
    """Return the active top-level user invocation context, if any."""
    return _ACTIVE_CALL.get()


def _is_internal_frame(frame: FrameType) -> bool:
    module_name = str(frame.f_globals.get("__name__", ""))
    if module_name == "iris" or module_name.startswith(_SKIP_MODULE_PREFIXES):
        return True
    filename = frame.f_code.co_filename
    if not filename or filename.startswith("<"):
        return True
    try:
        resolved = Path(filename).resolve()
        if resolved.is_relative_to(_IRIS_SRC_ROOT):
            return True
    except OSError:
        return False
    return False


def _display_path(filename: str) -> str:
    try:
        resolved = Path(filename).resolve()
        cwd = Path.cwd().resolve()
        if resolved.is_relative_to(cwd):
            return resolved.relative_to(cwd).as_posix()
        return resolved.as_posix()
    except OSError:
        return filename.replace("\\", "/")


def capture_user_callsite(*, context_lines: int = 3) -> SourceLocation | None:
    """Walk the current call stack to locate the outermost user frame calling Iris.

    Uses `sys._getframe` + stdlib `linecache` for near-zero overhead (<0.1 ms) and
    safe offline snippet embedding (±`context_lines` lines around the callsite).
    """
    try:
        frame: FrameType | None = sys._getframe(1)
    except (AttributeError, ValueError):
        return None

    chosen: FrameType | None = None
    while frame is not None:
        if not _is_internal_frame(frame):
            chosen = frame
            break
        frame = frame.f_back

    if chosen is None:
        return None

    filename = chosen.f_code.co_filename
    lineno = int(chosen.f_lineno)
    func_name = chosen.f_code.co_name or "<module>"

    snippet: list[SourceLine] = []
    start_line = max(1, lineno - context_lines)
    end_line = lineno + context_lines
    for cur in range(start_line, end_line + 1):
        raw = linecache.getline(filename, cur)
        if not raw:
            continue
        snippet.append(
            SourceLine(
                line=cur,
                text=raw.rstrip("\r\n"),
                current=cur == lineno,
            )
        )

    return SourceLocation(
        file=_display_path(filename),
        line=lineno,
        function=func_name,
        snippet=snippet,
    )


@contextlib.contextmanager
def call_scope(
    api: str,
    *,
    goal: str | None = None,
    call_args: dict[str, Any] | None = None,
    source: SourceLocation | None = None,
    reuse_existing: bool = True,
) -> Iterator[CallContext]:
    """Bind a top-level user API invocation context for all nested trace events.

    When `reuse_existing=True` and an outer scope is already active (for example,
    `sync.Agent.act()` calling `AsyncAgent.act()`, or `AsyncAgent.act()` invoking
    `AsyncPrimitives.click()`), the existing scope is reused so every child step
    stays grouped under the real user API call and user callsite.
    """
    existing = _ACTIVE_CALL.get()
    if reuse_existing and existing is not None:
        yield existing
        return

    ctx = CallContext(
        invocation_id=next_invocation_id(),
        api=api,
        goal=goal,
        source=source or capture_user_callsite(),
        call_args=dict(call_args or {}),
    )
    token = _ACTIVE_CALL.set(ctx)
    try:
        yield ctx
    finally:
        _ACTIVE_CALL.reset(token)


def describe_component(obj: Any) -> str | None:
    """Extract a concise human-readable label for a VisionProvider or Grounder."""
    if obj is None:
        return None
    for attr in ("model_name", "model", "name"):
        val = getattr(obj, attr, None)
        if isinstance(val, str) and val.strip():
            return val.strip()
    base_url = getattr(obj, "base_url", None)
    if isinstance(base_url, str) and base_url.strip():
        return f"{type(obj).__name__} ({base_url.strip()})"
    return type(obj).__name__

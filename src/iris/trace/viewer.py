"""Zero-dependency interactive HTML Trace Viewer, Hub Index, and Markdown summary generator."""

from __future__ import annotations

import html
import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from iris.core.types import TraceEvent
from iris.trace.markdown import render_markdown_summary

_TEMPLATE_PATH = Path(__file__).with_name("_report_template.html")
_INDEX_TEMPLATE_PATH = Path(__file__).with_name("_index_template.html")
_DRIFT_THRESHOLD_PX = 15.0

_CACHE_LOCK = threading.Lock()
_RUN_SUMMARY_CACHE: dict[tuple[str, int, int], tuple[bool, str | None, dict[str, Any]]] = {}


@dataclass
class _TraceStatsAccumulator:
    total_ms: float = 0.0
    plan_ms: float = 0.0
    ground_ms: float = 0.0
    act_ms: float = 0.0
    verify_ms: float = 0.0
    in_tok: int = 0
    out_tok: int = 0
    thought_tok: int = 0
    img_tok: int = 0
    text_tok: int = 0
    deltas: list[float] = field(default_factory=list)
    grounded_count: int = 0
    cache_hits: int = 0
    batch_ids: set[str] = field(default_factory=set)
    batched_steps: int = 0
    saved_plans: int = 0
    plan_turns: int = 0
    primary_api: str | None = None
    primary_goal: str | None = None
    primary_source: str | None = None

    def add(self, ev: TraceEvent) -> None:
        if self.primary_api is None and ev.api:
            self.primary_api = ev.api
        if self.primary_goal is None and ev.goal:
            self.primary_goal = ev.goal
        if self.primary_source is None and ev.source is not None:
            self.primary_source = f"{ev.source.file}:{ev.source.line}"

        if ev.timings is not None:
            self.plan_ms += ev.timings.plan_ms
            self.ground_ms += ev.timings.ground_ms
            self.act_ms += ev.timings.act_ms
            self.verify_ms += ev.timings.verify_ms
            self.total_ms += ev.timings.total_ms
        else:
            self.total_ms += ev.latency_ms

        if ev.usage is not None:
            self.in_tok += ev.usage.input_tokens
            self.out_tok += ev.usage.output_tokens
            self.thought_tok += ev.usage.thoughts_tokens
            self.img_tok += ev.usage.image_tokens
            self.text_tok += ev.usage.text_tokens

        if ev.planner_grounder_delta_px is not None:
            self.deltas.append(ev.planner_grounder_delta_px)

        if ev.grounding_source in ("model", "cache"):
            self.grounded_count += 1
            if ev.grounding_source == "cache":
                self.cache_hits += 1

        if ev.batch is not None:
            self.batch_ids.add(ev.batch.id)
            self.batched_steps += 1
            if ev.batch.index > 0:
                self.saved_plans += 1
            else:
                self.plan_turns += 1
        elif (ev.timings is not None and ev.timings.plan_ms > 0) or ev.kind in ("finish", "fail"):
            self.plan_turns += 1


def _classify_drift(mean_drift: float | None) -> tuple[str, str]:
    if mean_drift is None:
        return "single_model", "Single-Model"
    if mean_drift < _DRIFT_THRESHOLD_PX:
        return "accurate", "Planner accurate — Single-Model viable"
    return "grounder_recommended", "Grounder recommended"


def load_trace_events(run_dir: Path) -> list[TraceEvent]:
    """Load all `TraceEvent` entries from `<run_dir>/trace.jsonl`."""
    events_path = run_dir / "trace.jsonl"
    if not events_path.exists():
        return []
    events: list[TraceEvent] = []
    for line in events_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        events.append(TraceEvent.model_validate_json(stripped))
    return events


def summarize_trace(events: list[TraceEvent]) -> dict[str, Any]:
    """Compute aggregate timing, token, cache, and Planner-vs-Grounder drift KPIs."""
    acc = _TraceStatsAccumulator()
    for ev in events:
        acc.add(ev)

    step_count = len(events)
    succeeded_count = sum(1 for e in events if e.succeeded)
    mean_drift = round(sum(acc.deltas) / len(acc.deltas), 1) if acc.deltas else None
    max_drift = round(max(acc.deltas), 1) if acc.deltas else None
    answer_tok = max(0, acc.out_tok - acc.thought_tok)
    thoughts_ratio = round(acc.thought_tok / acc.out_tok, 3) if acc.out_tok > 0 else None
    drift_status, drift_recommendation = _classify_drift(mean_drift)

    return {
        "step_count": step_count,
        "succeeded_count": succeeded_count,
        "failed_count": step_count - succeeded_count,
        "plan_turns": acc.plan_turns,
        "batch_count": len(acc.batch_ids),
        "batched_steps": acc.batched_steps,
        "saved_plans": acc.saved_plans,
        "total_ms": round(acc.total_ms, 1),
        "plan_ms": round(acc.plan_ms, 1),
        "ground_ms": round(acc.ground_ms, 1),
        "act_ms": round(acc.act_ms, 1),
        "verify_ms": round(acc.verify_ms, 1),
        "input_tokens": acc.in_tok,
        "output_tokens": acc.out_tok,
        "thoughts_tokens": acc.thought_tok,
        "answer_tokens": answer_tok,
        "image_tokens": acc.img_tok,
        "text_tokens": acc.text_tok,
        "total_tokens": acc.in_tok + acc.out_tok,
        "thoughts_ratio": thoughts_ratio,
        "drift_samples": len(acc.deltas),
        "mean_drift_px": mean_drift,
        "max_drift_px": max_drift,
        "drift_status": drift_status,
        "drift_recommendation": drift_recommendation,
        "grounded_count": acc.grounded_count,
        "cache_hits": acc.cache_hits,
        "cache_hit_rate": round(acc.cache_hits / acc.grounded_count, 3)
        if acc.grounded_count
        else None,
        "started_at": events[0].timestamp.isoformat() if events else None,
        "ended_at": events[-1].timestamp.isoformat() if events else None,
        "primary_api": acc.primary_api,
        "primary_goal": acc.primary_goal,
        "primary_source": acc.primary_source,
    }


def build_report_payload(run_dir: Path | str) -> dict[str, Any]:
    """Build the JSON-serializable report payload for a single trace run directory."""
    resolved_dir = Path(run_dir)
    events = load_trace_events(resolved_dir)
    summary = summarize_trace(events)
    return {
        "run_name": resolved_dir.name,
        "summary": summary,
        "events": [ev.model_dump(mode="json") for ev in events],
    }


def _cached_run_summary(
    run_dir: Path, events_file: Path
) -> tuple[bool, str | None, dict[str, Any], float]:
    stat = events_file.stat()
    cache_key = (str(run_dir.resolve()), stat.st_mtime_ns, stat.st_size)
    with _CACHE_LOCK:
        cached = _RUN_SUMMARY_CACHE.get(cache_key)
    if cached is not None:
        return cached[0], cached[1], cached[2], stat.st_mtime

    corrupt = False
    error_msg: str | None = None
    try:
        summary = summarize_trace(load_trace_events(run_dir))
    except Exception as exc:
        corrupt = True
        error_msg = str(exc)
        summary = summarize_trace([])

    with _CACHE_LOCK:
        if len(_RUN_SUMMARY_CACHE) > 256:
            _RUN_SUMMARY_CACHE.clear()
        _RUN_SUMMARY_CACHE[cache_key] = (corrupt, error_msg, summary)
    return corrupt, error_msg, summary, stat.st_mtime


def list_trace_runs(trace_root: Path | str) -> list[dict[str, Any]]:
    """List trace runs under `trace_root` sorted newest-first with cached summary KPIs.

    Malformed `trace.jsonl` files are reported as degraded entries rather than failing the listing.
    """
    root = Path(trace_root)
    if not root.exists():
        return []
    runs = sorted(
        [p for p in root.iterdir() if p.is_dir() and (p / "trace.jsonl").exists()],
        key=lambda p: (p / "trace.jsonl").stat().st_mtime,
        reverse=True,
    )
    items: list[dict[str, Any]] = []
    for run in runs:
        events_file = run / "trace.jsonl"
        corrupt, error_msg, summary, mtime = _cached_run_summary(run, events_file)
        entry: dict[str, Any] = {
            "run_name": run.name,
            "run_dir": str(run),
            "mtime": mtime,
            "has_report": (run / "report.html").exists(),
            "has_summary": (run / "summary.md").exists(),
            "summary": summary,
        }
        if corrupt:
            entry["corrupt"] = True
            entry["error"] = error_msg
        items.append(entry)
    return items


def generate_trace_report(run_dir: Path | str) -> Path:
    """Build a self-contained interactive `report.html` inside `run_dir` from `trace.jsonl`."""
    resolved_dir = Path(run_dir)
    payload = build_report_payload(resolved_dir)
    safe_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    safe_title = html.escape(resolved_dir.name, quote=True)
    template = _TEMPLATE_PATH.read_text(encoding="utf-8")
    rendered = template.replace("__RUN_NAME__", safe_title).replace("__REPORT_JSON__", safe_json)
    report_path = resolved_dir / "report.html"
    report_path.write_text(rendered, encoding="utf-8")
    return report_path


def render_viewer_shell() -> str:
    """Render a blank interactive Trace Viewer shell for client-side local folder/file loading."""
    payload: dict[str, Any] = {
        "run_name": "",
        "summary": summarize_trace([]),
        "events": [],
        "local_mode": True,
    }
    safe_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    template = _TEMPLATE_PATH.read_text(encoding="utf-8")
    return template.replace("__RUN_NAME__", "Local Trace").replace("__REPORT_JSON__", safe_json)


def render_index_page(trace_root: Path | str, *, allow_index: bool = True) -> str:
    """Render the flat Google-style Trace Hub root page (`GET /`)."""
    root_path = Path(trace_root).resolve()
    config = {
        "trace_root": str(root_path),
        "root_name": root_path.name or str(root_path),
        "allow_index": allow_index,
    }
    safe_json = json.dumps(config, ensure_ascii=False).replace("</", "<\\/")
    template = _INDEX_TEMPLATE_PATH.read_text(encoding="utf-8")
    return template.replace("__HUB_CONFIG_JSON__", safe_json)


def generate_markdown_summary(run_dir: Path | str) -> Path:
    """Generate an IDE-readable `summary.md` with KPIs, step table, and relative image embeds."""
    resolved_dir = Path(run_dir)
    events = load_trace_events(resolved_dir)
    summary = summarize_trace(events)
    markdown = render_markdown_summary(resolved_dir, events, summary)
    summary_path = resolved_dir / "summary.md"
    summary_path.write_text(markdown, encoding="utf-8")
    return summary_path

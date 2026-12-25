"""Zero-dependency interactive HTML Trace Viewer, Hub Index, and Markdown summary generator."""

from __future__ import annotations

import html
import json
import threading
from pathlib import Path
from typing import Any

from iris.core.types import TraceEvent

_TEMPLATE_PATH = Path(__file__).with_name("_report_template.html")
_INDEX_TEMPLATE_PATH = Path(__file__).with_name("_index_template.html")
_DRIFT_THRESHOLD_PX = 15.0

_CACHE_LOCK = threading.Lock()
_RUN_SUMMARY_CACHE: dict[tuple[str, int, int], tuple[bool, str | None, dict[str, Any]]] = {}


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
    total_ms = 0.0
    plan_ms = 0.0
    ground_ms = 0.0
    act_ms = 0.0
    verify_ms = 0.0
    in_tok = 0
    out_tok = 0
    thought_tok = 0
    img_tok = 0
    text_tok = 0
    deltas: list[float] = []
    grounded_count = 0
    cache_hits = 0
    batch_ids: set[str] = set()
    batched_steps = 0
    saved_plans = 0
    plan_turns = 0
    primary_api: str | None = None
    primary_goal: str | None = None
    primary_source: str | None = None

    for ev in events:
        if primary_api is None and ev.api:
            primary_api = ev.api
        if primary_goal is None and ev.goal:
            primary_goal = ev.goal
        if primary_source is None and ev.source is not None:
            primary_source = f"{ev.source.file}:{ev.source.line}"

        if ev.timings is not None:
            plan_ms += ev.timings.plan_ms
            ground_ms += ev.timings.ground_ms
            act_ms += ev.timings.act_ms
            verify_ms += ev.timings.verify_ms
            total_ms += ev.timings.total_ms
        else:
            total_ms += ev.latency_ms

        if ev.usage is not None:
            in_tok += ev.usage.input_tokens
            out_tok += ev.usage.output_tokens
            thought_tok += ev.usage.thoughts_tokens
            img_tok += ev.usage.image_tokens
            text_tok += ev.usage.text_tokens

        if ev.planner_grounder_delta_px is not None:
            deltas.append(ev.planner_grounder_delta_px)

        if ev.grounding_source in ("model", "cache"):
            grounded_count += 1
            if ev.grounding_source == "cache":
                cache_hits += 1

        if ev.batch is not None:
            batch_ids.add(ev.batch.id)
            batched_steps += 1
            if ev.batch.index > 0:
                saved_plans += 1
            else:
                plan_turns += 1
        elif (ev.timings is not None and ev.timings.plan_ms > 0) or ev.kind in ("finish", "fail"):
            plan_turns += 1

    step_count = len(events)
    succeeded_count = sum(1 for e in events if e.succeeded)
    mean_drift = round(sum(deltas) / len(deltas), 1) if deltas else None
    max_drift = round(max(deltas), 1) if deltas else None
    answer_tok = max(0, out_tok - thought_tok)
    thoughts_ratio = round(thought_tok / out_tok, 3) if out_tok > 0 else None

    if mean_drift is None:
        drift_status = "single_model"
        drift_recommendation = "Single-Model"
    elif mean_drift < _DRIFT_THRESHOLD_PX:
        drift_status = "accurate"
        drift_recommendation = "Planner accurate — Single-Model viable"
    else:
        drift_status = "grounder_recommended"
        drift_recommendation = "Grounder recommended"

    return {
        "step_count": step_count,
        "succeeded_count": succeeded_count,
        "failed_count": step_count - succeeded_count,
        "plan_turns": plan_turns,
        "batch_count": len(batch_ids),
        "batched_steps": batched_steps,
        "saved_plans": saved_plans,
        "total_ms": round(total_ms, 1),
        "plan_ms": round(plan_ms, 1),
        "ground_ms": round(ground_ms, 1),
        "act_ms": round(act_ms, 1),
        "verify_ms": round(verify_ms, 1),
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "thoughts_tokens": thought_tok,
        "answer_tokens": answer_tok,
        "image_tokens": img_tok,
        "text_tokens": text_tok,
        "total_tokens": in_tok + out_tok,
        "thoughts_ratio": thoughts_ratio,
        "drift_samples": len(deltas),
        "mean_drift_px": mean_drift,
        "max_drift_px": max_drift,
        "drift_status": drift_status,
        "drift_recommendation": drift_recommendation,
        "grounded_count": grounded_count,
        "cache_hits": cache_hits,
        "cache_hit_rate": round(cache_hits / grounded_count, 3) if grounded_count else None,
        "started_at": events[0].timestamp.isoformat() if events else None,
        "ended_at": events[-1].timestamp.isoformat() if events else None,
        "primary_api": primary_api,
        "primary_goal": primary_goal,
        "primary_source": primary_source,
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


def _fmt_ms(value: float | None) -> str:
    if value is None:
        return "-"
    if value >= 1000.0:
        return f"{value / 1000.0:.2f}s"
    return f"{value:.0f}ms"


def _fmt_pct(part: float, total: float) -> str:
    if total <= 0:
        return "0%"
    return f"{(part / total) * 100.0:.1f}%"


def _fmt_action_args(args: dict[str, Any]) -> str:
    if not args:
        return ""
    parts: list[str] = []
    for key, val in args.items():
        if val is None:
            continue
        if isinstance(val, str):
            shown = val if len(val) <= 48 else val[:47] + "…"
            parts.append(f'{key}="{shown}"')
        elif isinstance(val, list):
            parts.append(f"{key}={val!r}")
        else:
            parts.append(f"{key}={val}")
    return ", ".join(parts)


def _md_cell(text: str | None, *, max_len: int = 80) -> str:
    if not text:
        return "-"
    cleaned = " ".join(text.splitlines()).replace("|", "\\|").strip()
    if len(cleaned) > max_len:
        return cleaned[: max_len - 1].rstrip() + "…"
    return cleaned


def generate_markdown_summary(run_dir: Path | str) -> Path:
    """Generate an IDE-readable `summary.md` with KPIs, step table, and relative image embeds."""
    resolved_dir = Path(run_dir)
    events = load_trace_events(resolved_dir)
    s = summarize_trace(events)

    step_count: int = s["step_count"]
    succeeded_count: int = s["succeeded_count"]
    if step_count == 0:
        status_label = "EMPTY"
    elif succeeded_count == step_count:
        status_label = "PASSED"
    else:
        status_label = f"FAILED ({s['failed_count']} failed)"

    status_line = f"**Status:** {status_label} ({succeeded_count}/{step_count} steps succeeded)"
    if s["saved_plans"] > 0:
        status_line += f" · **Plans:** {s['plan_turns']} (−{s['saved_plans']} batched)"
    if s["started_at"]:
        status_line += f" · **Started:** `{s['started_at']}`"
    lines: list[str] = [
        f"# Iris Trace Summary — `{resolved_dir.name}`",
        "",
        status_line,
    ]
    if s["primary_api"] or s["primary_source"]:
        call_bits: list[str] = []
        if s["primary_api"]:
            call_bits.append(f"**API:** `{s['primary_api']}`")
        if s["primary_source"]:
            call_bits.append(f"**Callsite:** `{s['primary_source']}`")
        lines.append(" · ".join(call_bits))
    if s["primary_goal"]:
        lines.append(f"**Goal:** {s['primary_goal']}")
    lines.append("")

    # KPI Summary Table
    phase_sum = float(s["plan_ms"] + s["ground_ms"] + s["act_ms"] + s["verify_ms"])
    if phase_sum > 0:
        time_detail = (
            f"Plan {_fmt_ms(s['plan_ms'])} ({_fmt_pct(s['plan_ms'], phase_sum)}) · "
            f"Ground {_fmt_ms(s['ground_ms'])} ({_fmt_pct(s['ground_ms'], phase_sum)}) · "
            f"Act {_fmt_ms(s['act_ms'])} ({_fmt_pct(s['act_ms'], phase_sum)}) · "
            f"Verify {_fmt_ms(s['verify_ms'])} ({_fmt_pct(s['verify_ms'], phase_sum)})"
        )
    else:
        time_detail = "No phase breakdown recorded"

    if s["total_tokens"] > 0:
        thoughts_pct = (
            f" ({s['thoughts_ratio'] * 100:.0f}% thoughts)"
            if s["thoughts_ratio"] is not None
            else ""
        )
        token_detail = (
            f"In {s['input_tokens']:,} (img {s['image_tokens']:,} · txt {s['text_tokens']:,}) · "
            f"Out {s['output_tokens']:,} (ans {s['answer_tokens']:,} · "
            f"thoughts {s['thoughts_tokens']:,}){thoughts_pct}"
        )
    else:
        token_detail = "No token usage recorded"

    if s["mean_drift_px"] is not None:
        drift_val = f"{s['mean_drift_px']:.1f} px"
        rec_text = str(s["drift_recommendation"])
        if " — " in rec_text:
            lead, tail = rec_text.split(" — ", 1)
            rec_text = f"{lead} ({tail})"
        drift_detail = (
            f"max {s['max_drift_px']:.1f} px ({s['drift_samples']} pairs) · {rec_text}"
        )
    else:
        drift_val = "N/A"
        drift_detail = str(s["drift_recommendation"])

    if s["cache_hit_rate"] is not None:
        cache_val = f"{s['cache_hit_rate'] * 100:.0f}%"
        cache_detail = f"{s['cache_hits']}/{s['grounded_count']} grounded hits"
    else:
        cache_val = "N/A"
        cache_detail = "No grounder calls"

    lines.extend(
        [
            "## Executive KPIs",
            "",
            "| Metric | Value | Details |",
            "| :--- | :--- | :--- |",
            f"| **Steps** | **{succeeded_count}/{step_count}** | {status_label} |",
            f"| **Total Time** | **{_fmt_ms(s['total_ms'])}** | {time_detail} |",
            f"| **Total Tokens** | **{s['total_tokens']:,}** | {token_detail} |",
            f"| **LLM ↔ Grounder Drift** | **{drift_val}** | {drift_detail} |",
            f"| **Cache Hit Rate** | **{cache_val}** | {cache_detail} |",
            "",
        ]
    )

    if not events:
        lines.extend(["_No trace events recorded._", ""])
        summary_path = resolved_dir / "summary.md"
        summary_path.write_text("\n".join(lines), encoding="utf-8")
        return summary_path

    # Step-by-step table
    lines.extend(
        [
            "## Step Timeline",
            "",
            "| # | Action | Status | Target | Time | Tokens | Drift | Source | Verified |",
            "| :---: | :--- | :---: | :--- | ---: | ---: | ---: | :---: | :---: |",
        ]
    )
    for ev in events:
        ev_status = "PASS" if ev.succeeded else "FAIL"
        tok_str = f"{ev.usage.total_tokens:,}" if ev.usage is not None else "-"
        drift_str = (
            f"Δ {ev.planner_grounder_delta_px:.1f}px"
            if ev.planner_grounder_delta_px is not None
            else "-"
        )
        src_str = ev.grounding_source or "-"
        ver_str = "PASS" if ev.verified is True else ("FAIL" if ev.verified is False else "-")
        base_target = (
            (ev.reasoning or ev.target)
            if ev.kind == "finish"
            else (ev.target or ev.reasoning)
        )
        if isinstance(ev.action_args.get("text"), str) and ev.action_args["text"]:
            snippet = str(ev.action_args["text"])
            base_target = f'"{snippet}" — {base_target}' if base_target else f'"{snippet}"'
        lines.append(
            f"| {ev.step} | `{ev.kind}` | {ev_status} | "
            f"{_md_cell(base_target, max_len=60)} | "
            f"{_fmt_ms(ev.latency_ms)} | {tok_str} | {drift_str} | {src_str} | {ver_str} |"
        )
    lines.append("")

    # Detailed step sections with image embeds
    lines.extend(["## Step Details", ""])
    for ev in events:
        badge = "PASS" if ev.succeeded else "FAIL"
        lines.append(f"### Step {ev.step} — `{ev.kind}` [{badge}]")
        lines.append("")

        time_line = f"**Time:** {_fmt_ms(ev.latency_ms)}"
        if ev.timings is not None:
            time_line += (
                f" (Plan {_fmt_ms(ev.timings.plan_ms)} · Ground {_fmt_ms(ev.timings.ground_ms)} · "
                f"Act {_fmt_ms(ev.timings.act_ms)} · Verify {_fmt_ms(ev.timings.verify_ms)})"
            )
        lines.append(time_line + "  ")
        secondary_bits: list[str] = []
        if ev.usage is not None:
            secondary_bits.append(
                f"**Tokens:** {ev.usage.total_tokens:,} "
                f"(in {ev.usage.input_tokens:,} / out {ev.usage.output_tokens:,}, "
                f"thoughts {ev.usage.thoughts_tokens:,})"
            )
        if ev.planner_grounder_delta_px is not None:
            secondary_bits.append(f"**Drift:** Δ {ev.planner_grounder_delta_px:.1f} px")
        if ev.grounding_source:
            secondary_bits.append(f"**Source:** `{ev.grounding_source}`")
        if ev.diff_ratio is not None:
            secondary_bits.append(f"**Diff:** {ev.diff_ratio * 100:.2f}%")
        if secondary_bits:
            lines.append(" · ".join(secondary_bits))
        lines.append("")

        if ev.api:
            inv = f" (`{ev.invocation_id}`)" if ev.invocation_id else ""
            lines.append(f"- **API:** `{ev.api}`{inv}")
        if ev.source is not None:
            lines.append(
                f"- **Callsite:** `{ev.source.file}:{ev.source.line}` (`{ev.source.function}`)"
            )
        if ev.goal:
            lines.append(f"- **Goal:** {ev.goal}")
        args_str = _fmt_action_args(ev.action_args)
        if args_str:
            lines.append(f"- **Args:** `{args_str}`")
        if ev.target:
            lines.append(f"- **Target:** {ev.target}")
        if ev.reasoning:
            lines.append(f"- **Reasoning:** {ev.reasoning}")
        if ev.expected_outcome:
            lines.append(f"- **Expected Outcome:** {ev.expected_outcome}")
        if ev.point is not None:
            lines.append(f"- **Executed Point:** `({ev.point.x:.4f}, {ev.point.y:.4f})`")
        if ev.planner_point is not None:
            lines.append(
                f"- **Planner Point:** `({ev.planner_point.x:.4f}, {ev.planner_point.y:.4f})`"
            )
        if ev.verification_reason:
            ver_tag = "PASS" if ev.verified else "FAIL"
            lines.append(f"- **Verification ({ver_tag}):** {ev.verification_reason}")
        if ev.error:
            if "\n" in ev.error or len(ev.error) > 100:
                lines.extend(["- **Error:**", "", "```text", ev.error, "```"])
            else:
                lines.append(f"- **Error:** `{ev.error}`")
        lines.append("")

        raw_artifacts = ev.metadata.get("artifacts") if isinstance(ev.metadata, dict) else None
        artifacts = raw_artifacts if isinstance(raw_artifacts, dict) else {}
        annotated = artifacts.get("annotated_screenshot")
        after = artifacts.get("after_screenshot")
        raw = artifacts.get("raw_screenshot")

        if annotated and after:
            lines.extend(
                [
                    "| Annotated (Before) | After |",
                    "| :---: | :---: |",
                    f"| ![Step {ev.step} annotated]({annotated}) "
                    f"| ![Step {ev.step} after]({after}) |",
                    "",
                ]
            )
        elif annotated:
            lines.extend([f"![Step {ev.step} — {ev.kind}]({annotated})", ""])
        elif after:
            lines.extend([f"![Step {ev.step} — after]({after})", ""])

        if raw:
            lines.append(f"[View raw screenshot]({raw})")
            lines.append("")

    if (resolved_dir / "report.html").exists():
        lines.extend(["---", "", "Interactive viewer: [`report.html`](report.html)", ""])

    summary_path = resolved_dir / "summary.md"
    summary_path.write_text("\n".join(lines), encoding="utf-8")
    return summary_path

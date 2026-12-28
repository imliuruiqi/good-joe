"""IDE-readable Markdown trace summary report generator (`summary.md`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from iris.core.types import TraceEvent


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


def _render_kpi_table(summary: dict[str, Any], *, status_label: str) -> list[str]:
    step_count: int = summary["step_count"]
    succeeded_count: int = summary["succeeded_count"]

    phase_sum = float(
        summary["plan_ms"] + summary["ground_ms"] + summary["act_ms"] + summary["verify_ms"]
    )
    if phase_sum > 0:
        time_detail = (
            f"Plan {_fmt_ms(summary['plan_ms'])} ({_fmt_pct(summary['plan_ms'], phase_sum)}) · "
            f"Ground {_fmt_ms(summary['ground_ms'])} "
            f"({_fmt_pct(summary['ground_ms'], phase_sum)}) · "
            f"Act {_fmt_ms(summary['act_ms'])} ({_fmt_pct(summary['act_ms'], phase_sum)}) · "
            f"Verify {_fmt_ms(summary['verify_ms'])} ({_fmt_pct(summary['verify_ms'], phase_sum)})"
        )
    else:
        time_detail = "No phase breakdown recorded"

    if summary["total_tokens"] > 0:
        thoughts_pct = (
            f" ({summary['thoughts_ratio'] * 100:.0f}% thoughts)"
            if summary["thoughts_ratio"] is not None
            else ""
        )
        token_detail = (
            f"In {summary['input_tokens']:,} "
            f"(img {summary['image_tokens']:,} · txt {summary['text_tokens']:,}) · "
            f"Out {summary['output_tokens']:,} "
            f"(ans {summary['answer_tokens']:,} · thoughts {summary['thoughts_tokens']:,})"
            f"{thoughts_pct}"
        )
    else:
        token_detail = "No token usage recorded"

    if summary["mean_drift_px"] is not None:
        drift_val = f"{summary['mean_drift_px']:.1f} px"
        rec_text = str(summary["drift_recommendation"])
        if " — " in rec_text:
            lead, tail = rec_text.split(" — ", 1)
            rec_text = f"{lead} ({tail})"
        drift_detail = (
            f"max {summary['max_drift_px']:.1f} px ({summary['drift_samples']} pairs) · {rec_text}"
        )
    else:
        drift_val = "N/A"
        drift_detail = str(summary["drift_recommendation"])

    if summary["cache_hit_rate"] is not None:
        cache_val = f"{summary['cache_hit_rate'] * 100:.0f}%"
        cache_detail = f"{summary['cache_hits']}/{summary['grounded_count']} grounded hits"
    else:
        cache_val = "N/A"
        cache_detail = "No grounder calls"

    return [
        "## Executive KPIs",
        "",
        "| Metric | Value | Details |",
        "| :--- | :--- | :--- |",
        f"| **Steps** | **{succeeded_count}/{step_count}** | {status_label} |",
        f"| **Total Time** | **{_fmt_ms(summary['total_ms'])}** | {time_detail} |",
        f"| **Total Tokens** | **{summary['total_tokens']:,}** | {token_detail} |",
        f"| **LLM ↔ Grounder Drift** | **{drift_val}** | {drift_detail} |",
        f"| **Cache Hit Rate** | **{cache_val}** | {cache_detail} |",
        "",
    ]


def _render_step_timeline(events: list[TraceEvent]) -> list[str]:
    lines = [
        "## Step Timeline",
        "",
        "| # | Action | Status | Target | Time | Tokens | Drift | Source | Verified |",
        "| :---: | :--- | :---: | :--- | ---: | ---: | ---: | :---: | :---: |",
    ]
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
    return lines


def _render_step_metrics(ev: TraceEvent) -> list[str]:
    time_line = f"**Time:** {_fmt_ms(ev.latency_ms)}"
    if ev.timings is not None:
        time_line += (
            f" (Plan {_fmt_ms(ev.timings.plan_ms)} · Ground {_fmt_ms(ev.timings.ground_ms)} · "
            f"Act {_fmt_ms(ev.timings.act_ms)} · Verify {_fmt_ms(ev.timings.verify_ms)})"
        )
    lines = [time_line + "  "]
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
    return lines


def _render_step_fields(ev: TraceEvent) -> list[str]:
    lines: list[str] = []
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
    for label, val in (
        ("Target", ev.target),
        ("Reasoning", ev.reasoning),
        ("Expected Outcome", ev.expected_outcome),
    ):
        if val:
            lines.append(f"- **{label}:** {val}")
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
    return lines


def _render_step_images(ev: TraceEvent) -> list[str]:
    raw_artifacts = ev.metadata.get("artifacts") if isinstance(ev.metadata, dict) else None
    artifacts = raw_artifacts if isinstance(raw_artifacts, dict) else {}
    annotated = artifacts.get("annotated_screenshot")
    after = artifacts.get("after_screenshot")
    raw = artifacts.get("raw_screenshot")

    lines: list[str] = []
    if annotated and after:
        lines.extend(
            [
                "| Annotated (Before) | After |",
                "| :---: | :---: |",
                f"| ![Step {ev.step} annotated]({annotated}) | ![Step {ev.step} after]({after}) |",
                "",
            ]
        )
    elif annotated:
        lines.extend([f"![Step {ev.step} — {ev.kind}]({annotated})", ""])
    elif after:
        lines.extend([f"![Step {ev.step} — after]({after})", ""])
    if raw:
        lines.extend([f"[View raw screenshot]({raw})", ""])
    return lines


def _render_step_detail(ev: TraceEvent) -> list[str]:
    badge = "PASS" if ev.succeeded else "FAIL"
    return [
        f"### Step {ev.step} — `{ev.kind}` [{badge}]",
        "",
        *_render_step_metrics(ev),
        *_render_step_fields(ev),
        *_render_step_images(ev),
    ]


def render_markdown_summary(
    run_dir: Path,
    events: list[TraceEvent],
    summary: dict[str, Any],
) -> str:
    """Render the full Markdown text for `summary.md`."""
    step_count: int = summary["step_count"]
    succeeded_count: int = summary["succeeded_count"]
    if step_count == 0:
        status_label = "EMPTY"
    elif succeeded_count == step_count:
        status_label = "PASSED"
    else:
        status_label = f"FAILED ({summary['failed_count']} failed)"

    status_line = f"**Status:** {status_label} ({succeeded_count}/{step_count} steps succeeded)"
    if summary["saved_plans"] > 0:
        status_line += f" · **Plans:** {summary['plan_turns']} (−{summary['saved_plans']} batched)"
    if summary["started_at"]:
        status_line += f" · **Started:** `{summary['started_at']}`"

    lines: list[str] = [f"# Iris Trace Summary — `{run_dir.name}`", "", status_line]
    if summary["primary_api"] or summary["primary_source"]:
        call_bits: list[str] = []
        if summary["primary_api"]:
            call_bits.append(f"**API:** `{summary['primary_api']}`")
        if summary["primary_source"]:
            call_bits.append(f"**Callsite:** `{summary['primary_source']}`")
        lines.append(" · ".join(call_bits))
    if summary["primary_goal"]:
        lines.append(f"**Goal:** {summary['primary_goal']}")
    lines.append("")

    lines.extend(_render_kpi_table(summary, status_label=status_label))
    if not events:
        lines.extend(["_No trace events recorded._", ""])
        return "\n".join(lines)

    lines.extend(_render_step_timeline(events))
    lines.extend(["## Step Details", ""])
    for ev in events:
        lines.extend(_render_step_detail(ev))

    if (run_dir / "report.html").exists():
        lines.extend(["---", "", "Interactive viewer: [`report.html`](report.html)", ""])
    return "\n".join(lines)

"""Unit tests for visual tracing, dual-marker annotations, HTML/Markdown viewer, and server."""

from __future__ import annotations

import asyncio
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from PIL import Image
from typer.testing import CliRunner

from iris.cli.app import app as cli_app
from iris.core.protocols import Tracer
from iris.core.types import (
    BatchInfo,
    NormalizedBox,
    NormalizedPoint,
    Screenshot,
    SourceLine,
    SourceLocation,
    StepTimings,
    TokenUsage,
    TraceEvent,
)
from iris.trace import (
    LocalArtifactTracer,
    NoOpTracer,
    annotate_screenshot,
    generate_markdown_summary,
    generate_trace_report,
    list_trace_runs,
    load_trace_events,
    start_trace_server,
    summarize_trace,
)


def _sample_event(
    *,
    step: int = 1,
    kind: str = "click",
    delta_px: float | None = 9.6,
    thoughts_tokens: int = 40,
    output_tokens: int = 90,
    grounding_source: str | None = "model",
    succeeded: bool = True,
    verified: bool | None = True,
    error: str | None = None,
) -> TraceEvent:
    return TraceEvent(
        step=step,
        kind=kind,
        target="Submit button",
        point=NormalizedPoint(x=0.5, y=0.5),
        planner_point=NormalizedPoint(x=0.47, y=0.5) if delta_px is not None else None,
        planner_grounder_delta_px=delta_px,
        box=NormalizedBox(x1=0.4, y1=0.4, x2=0.6, y2=0.6),
        grounding_source=grounding_source,  # type: ignore[arg-type]
        succeeded=succeeded,
        latency_ms=123.4,
        timings=StepTimings(
            plan_ms=80.0, ground_ms=30.0, act_ms=10.0, verify_ms=3.4, total_ms=123.4
        ),
        usage=TokenUsage(
            input_tokens=1300,
            output_tokens=output_tokens,
            thoughts_tokens=thoughts_tokens,
            image_tokens=1100,
            text_tokens=200,
        ),
        reasoning="Submit form",
        expected_outcome="Confirmation banner appears",
        verified=verified,
        verification_reason="Screen changed (5.1%)" if verified is not None else None,
        error=error,
    )


async def test_local_artifact_tracer_writes_jsonl_png_html_and_markdown(tmp_path: Path) -> None:
    # Default saves raw_screenshot automatically and writes banner-free annotated PNGs.
    tracer = LocalArtifactTracer(tmp_path, run_name="unit_run")
    assert isinstance(tracer, Tracer)

    before = Screenshot.from_pil(Image.new("RGB", (320, 200), color=(240, 240, 240)))
    after = Screenshot.from_pil(Image.new("RGB", (320, 200), color=(220, 245, 220)))
    await tracer.record(_sample_event(), screenshot=before, after_screenshot=after)

    assert tracer.events_path.exists()
    assert tracer.report_path.exists()
    assert tracer.summary_path.exists()

    lines = tracer.events_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["kind"] == "click"
    assert payload["planner_grounder_delta_px"] == pytest.approx(9.6)
    assert payload["metadata"]["artifacts"]["annotated_screenshot"] == "step_0001_click.png"
    assert payload["metadata"]["artifacts"]["raw_screenshot"] == "step_0001_click_raw.png"
    assert (tracer.run_dir / "step_0001_click.png").exists()
    assert (tracer.run_dir / "step_0001_click_raw.png").exists()
    assert (tracer.run_dir / "step_0001_click_after.png").exists()

    # Annotated PNG has zero baked black bar or top-left HUD pill obstructing the title bar.
    with Image.open(tracer.run_dir / "step_0001_click.png") as ann:
        assert ann.getpixel((20, 20)) == (240, 240, 240)
        assert ann.getpixel((160, 12)) == (240, 240, 240)

    summary = summarize_trace(load_trace_events(tracer.run_dir))
    assert summary["total_tokens"] == 1390
    assert summary["thoughts_tokens"] == 40
    assert summary["answer_tokens"] == 50
    assert summary["text_tokens"] == 200
    assert summary["mean_drift_px"] == pytest.approx(9.6)
    assert summary["drift_status"] == "accurate"
    assert "Single-Model viable" in summary["drift_recommendation"]

    html = generate_trace_report(tracer.run_dir).read_text(encoding="utf-8")
    assert "Iris Trace Viewer" in html
    assert "Submit button" in html
    assert "data-theme" in html
    assert "localStorage" in html
    assert "iris-trace-theme" in html
    assert "compareHandle" in html
    assert "/api/runs" in html
    assert "Planner accurate" in html

    md = generate_markdown_summary(tracer.run_dir).read_text(encoding="utf-8")
    assert "# Iris Trace Summary — `unit_run`" in md
    assert "## Executive KPIs" in md
    assert "## Step Timeline" in md
    assert "![Step 1 annotated](step_0001_click.png)" in md
    assert "![Step 1 after](step_0001_click_after.png)" in md
    assert "Submit form" in md
    assert "Screen changed (5.1%)" in md
    assert "report.html" in md

    runner = CliRunner()
    list_res = runner.invoke(cli_app, ["trace", "list", "--trace-dir", str(tmp_path)])
    assert list_res.exit_code == 0
    assert "unit_run" in list_res.stdout

    view_res = runner.invoke(cli_app, ["trace", "view", str(tracer.run_dir), "--no-open"])
    assert view_res.exit_code == 0
    view_json = json.loads(view_res.stdout)
    assert view_json["report"].endswith("report.html")
    assert view_json["summary_md"].endswith("summary.md")


def test_report_template_has_zero_external_cdn_dependencies() -> None:
    template_path = Path("src/iris/trace/_report_template.html")
    index_path = Path("src/iris/trace/_index_template.html")
    content = template_path.read_text(encoding="utf-8")
    index_content = index_path.read_text(encoding="utf-8")

    for doc in (content, index_content):
        assert "http://" not in doc
        assert "https://" not in doc
        assert "#1a73e8" in doc.lower()

    # Flat edge-to-edge hairline layout (no floating #F0F4F9 shell cards or left stripe)
    assert "#f0f4f9" not in content.lower()
    assert ".step-row" not in content
    assert ".step-item" in content
    assert "telemetry-bar" in content
    assert "backToHubLink" in content

    # Hierarchical call tree, O(1) active row update, Smart Focus, always-step wheel, <details>
    assert "buildTimelineDOM" in content
    assert "updateActiveTimelineRow" in content
    assert "call-group" in content
    assert "zoomSmart" in content
    assert "toggleSmartFocus" in content
    assert "handleStageWheel" in content
    assert "iris-trace-prefs-v1" in content
    assert "preferredTab" in content
    assert "preferredMarkers" in content
    assert "preferredZoomMode" in content
    assert "openDetails" in content
    assert "toggleInspector" in content
    assert "toggleSidebar" in content
    assert "toggleTelemetry" in content
    assert "ResizeObserver" in content
    assert "min-width: 340px" in content
    assert "min-width: 210px" in content
    assert "min-width: 260px" in content
    assert "@media (max-width: 900px)" in content
    assert "executedBeaconSvg" in content
    assert "PLANNER_RING_SVG" in content
    assert 'stroke-dasharray="3 2"' in content
    assert "details class=\"insp-details\"" in content
    assert "Call &amp; Source" in content
    assert "Context &amp; Reasoning" in content
    assert "Diagnostics &amp; Raw" in content
    assert "loupeBox" in content
    assert "loupeMagLabel" in content
    assert "IRIS_LOAD_LOCAL" in content

    # Retained P0/P1/P2 invariants
    assert "pin-executed" in content
    assert "pin-planner" in content
    assert "pin-ripple" in content
    assert "@keyframes targetPulse" in content
    assert "markersToggle" in content
    assert "humanAction" in content
    assert "Type text" in content
    assert ".run-error-pill[hidden]" in content
    assert "outline: 1px solid var(--border)" in content
    assert "e.metaKey || e.ctrlKey || e.altKey" in content
    assert "u.text_tokens != null" in content
    assert "--text-3: #5f6368" in content.lower()
    assert "--warn: #924d00" in content.lower()
    assert "--text-3: #8e9499" in content.lower()
    assert "bottom: 10px" in content
    assert "is-faded" in content
    assert "prefers-color-scheme: dark" in content
    assert "summaryMdLink" in content
    assert "is-panning" in content
    assert "Other" in content

    # Hub index local loader invariants
    assert "webkitdirectory" in index_content
    assert "Open trace.jsonl" in index_content
    assert "IRIS_VIEWER_READY" in index_content


def test_summarize_trace_drift_recommendations_and_empty_run(tmp_path: Path) -> None:
    empty_summary = summarize_trace([])
    assert empty_summary["step_count"] == 0
    assert empty_summary["drift_status"] == "single_model"
    assert empty_summary["drift_recommendation"] == "Single-Model"

    empty_dir = tmp_path / "empty_run"
    empty_dir.mkdir()
    md = generate_markdown_summary(empty_dir).read_text(encoding="utf-8")
    assert "EMPTY" in md
    assert "_No trace events recorded._" in md

    high_drift = summarize_trace(
        [_sample_event(delta_px=22.4, thoughts_tokens=70, output_tokens=100)]
    )
    assert high_drift["drift_status"] == "grounder_recommended"
    assert high_drift["drift_recommendation"] == "Grounder recommended"
    assert high_drift["thoughts_ratio"] == pytest.approx(0.7)

    no_drift = summarize_trace([_sample_event(delta_px=None, grounding_source=None)])
    assert no_drift["drift_status"] == "single_model"
    assert no_drift["cache_hit_rate"] is None


def test_markdown_summary_polish_finish_reasoning_and_long_error(tmp_path: Path) -> None:
    run_dir = tmp_path / "polish_run"
    run_dir.mkdir()
    events = [
        _sample_event(step=1, kind="click", error="line1\nline2 traceback details"),
        TraceEvent(
            step=2,
            kind="finish",
            target="Long original goal prompt text that should not win in table",
            reasoning="Confirmed green banner is visible.",
            succeeded=True,
            latency_ms=500.0,
        ),
    ]
    with (run_dir / "trace.jsonl").open("w", encoding="utf-8") as fh:
        for ev in events:
            fh.write(ev.model_dump_json() + "\n")

    md = generate_markdown_summary(run_dir).read_text(encoding="utf-8")
    assert "· Planner accurate (Single-Model viable)" in md
    assert "— Planner accurate —" not in md
    assert "Confirmed green banner is visible." in md
    assert "| 2 | `finish` | PASS | Confirmed green banner is visible." in md
    assert "```text\nline1\nline2 traceback details\n```" in md


def test_callsite_instrumentation_roundtrip_and_cli_targets(tmp_path: Path) -> None:
    run_dir = tmp_path / "callsite_run"
    run_dir.mkdir()
    src_loc = SourceLocation(
        file="tests/integration/test_act_live.py",
        line=169,
        function="test_submit_form",
        snippet=[
            SourceLine(line=168, text="agent = Agent(vision='demo')", current=False),
            SourceLine(line=169, text="res = agent.act('Submit form')", current=True),
        ],
    )
    ev1 = TraceEvent(
        step=1,
        kind="type_text",
        invocation_id="call_0001",
        api="agent.act",
        goal="Submit form with Iris2026",
        action_args={"text": "Iris2026"},
        source=src_loc,
        target="Project Name input",
        diff_ratio=0.1425,
        prompt_context={"mode": "dual-model", "max_steps": 6, "history_steps": 0},
        succeeded=True,
        latency_ms=1200.0,
    )
    (run_dir / "trace.jsonl").write_text(ev1.model_dump_json() + "\n", encoding="utf-8")

    summary = summarize_trace(load_trace_events(run_dir))
    assert summary["primary_api"] == "agent.act"
    assert summary["primary_goal"] == "Submit form with Iris2026"
    assert summary["primary_source"] == "tests/integration/test_act_live.py:169"

    md = generate_markdown_summary(run_dir).read_text(encoding="utf-8")
    assert "`agent.act`" in md
    assert "`tests/integration/test_act_live.py:169`" in md
    assert 'text="Iris2026"' in md
    assert "14.25%" in md

    html = generate_trace_report(run_dir).read_text(encoding="utf-8")
    assert "test_act_live.py" in html
    assert "call_0001" in html
    assert "Iris2026" in html

    runner = CliRunner()
    # Passing a trace.jsonl file directly works
    file_res = runner.invoke(cli_app, ["trace", "view", str(run_dir / "trace.jsonl"), "--no-open"])
    assert file_res.exit_code == 0
    file_json = json.loads(file_res.stdout)
    assert file_json["report"].endswith("report.html")

    # Passing the root trace folder returns root info cleanly
    root_res = runner.invoke(cli_app, ["trace", "view", str(tmp_path), "--no-open"])
    assert root_res.exit_code == 0
    root_json = json.loads(root_res.stdout)
    assert root_json["run_count"] == 1


def test_trace_http_server_apis_static_files_and_port_fallback(tmp_path: Path) -> None:
    tracer_a = LocalArtifactTracer(tmp_path, run_name="run_alpha")
    shot = Screenshot.from_pil(Image.new("RGB", (64, 48), color=(100, 140, 200)))
    asyncio.run(tracer_a.record(_sample_event(step=1, kind="click"), screenshot=shot))

    tracer_b = LocalArtifactTracer(tmp_path, run_name="run_beta")
    asyncio.run(
        tracer_b.record(
            _sample_event(step=1, kind="type_text", succeeded=False, error="Focus lost"),
            screenshot=shot,
        )
    )

    corrupt_dir = tmp_path / "run_corrupt"
    corrupt_dir.mkdir()
    (corrupt_dir / "trace.jsonl").write_text("{not valid json\n", encoding="utf-8")

    runs = list_trace_runs(tmp_path)
    assert len(runs) == 3
    by_name = {r["run_name"]: r for r in runs}
    assert {"run_alpha", "run_beta", "run_corrupt"} == set(by_name)
    assert by_name["run_corrupt"].get("corrupt") is True

    server, port = start_trace_server(tmp_path, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"

        # GET / returns 200 HTML Root Hub (NOT 302 redirect!)
        with urllib.request.urlopen(f"{base}/") as resp:
            assert resp.status == 200
            assert "text/html" in resp.headers.get("Content-Type", "")
            hub_html = resp.read().decode("utf-8")
            assert "Iris Trace Hub" in hub_html
            assert "\"allow_index\": true" in hub_html

        # GET /_viewer returns blank viewer shell for client-side local loading
        with urllib.request.urlopen(f"{base}/_viewer") as resp:
            assert resp.status == 200
            assert "text/html" in resp.headers.get("Content-Type", "")
            viewer_html = resp.read().decode("utf-8")
            assert "\"local_mode\": true" in viewer_html

        # Port-busy fallback picks a different ephemeral port cleanly.
        fallback_server, fallback_port = start_trace_server(tmp_path, port=port)
        try:
            assert fallback_port != port
            assert fallback_port > 0
        finally:
            fallback_server.server_close()

        # allow_index=False hides listing on / and returns 403 on /api/runs
        no_idx_server, no_idx_port = start_trace_server(tmp_path, port=0, allow_index=False)
        no_idx_thread = threading.Thread(target=no_idx_server.serve_forever, daemon=True)
        no_idx_thread.start()
        try:
            no_idx_base = f"http://127.0.0.1:{no_idx_port}"
            with urllib.request.urlopen(f"{no_idx_base}/") as resp:
                assert resp.status == 200
                assert "\"allow_index\": false" in resp.read().decode("utf-8")
            with pytest.raises(urllib.error.HTTPError) as exc_403:
                urllib.request.urlopen(f"{no_idx_base}/api/runs")
            assert exc_403.value.code == 403
        finally:
            no_idx_server.shutdown()
            no_idx_server.server_close()
            no_idx_thread.join(timeout=2.0)

        # GET /api/runs handles corrupt trace.jsonl gracefully without 500
        with urllib.request.urlopen(f"{base}/api/runs") as resp:
            assert resp.status == 200
            assert resp.headers.get("Cache-Control") == "no-store"
            data = json.loads(resp.read().decode("utf-8"))
            assert len(data["runs"]) == 3
            names = {r["run_name"] for r in data["runs"]}
            assert names == {"run_alpha", "run_beta", "run_corrupt"}

        # GET /api/run/run_alpha
        with urllib.request.urlopen(f"{base}/api/run/run_alpha") as resp:
            assert resp.status == 200
            payload = json.loads(resp.read().decode("utf-8"))
            assert payload["run_name"] == "run_alpha"
            assert payload["summary"]["succeeded_count"] == 1
            assert len(payload["events"]) == 1

        # GET /<run>/report.html (no-store) & PNG asset (private cache)
        with urllib.request.urlopen(f"{base}/run_alpha/report.html") as resp:
            assert resp.status == 200
            assert "text/html" in resp.headers.get("Content-Type", "")
            assert resp.headers.get("Cache-Control") == "no-store"
            assert b"Iris Trace Viewer" in resp.read()

        with urllib.request.urlopen(f"{base}/run_alpha/step_0001_click.png") as resp:
            assert resp.status == 200
            assert "image/png" in resp.headers.get("Content-Type", "")
            assert resp.headers.get("Cache-Control") == "private, max-age=300"

        # GET /api/run/missing -> 404
        with pytest.raises(urllib.error.HTTPError) as exc_404:
            urllib.request.urlopen(f"{base}/api/run/nonexistent")
        assert exc_404.value.code == 404

        # Path traversal & null byte rejected with 400
        with pytest.raises(urllib.error.HTTPError) as exc_bad:
            urllib.request.urlopen(f"{base}/api/run/..%2Fsecret")
        assert exc_bad.value.code == 400

        with pytest.raises(urllib.error.HTTPError) as exc_null:
            urllib.request.urlopen(f"{base}/run_alpha/foo%00.png")
        assert exc_null.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


async def test_noop_tracer_protocol() -> None:
    tracer = NoOpTracer()
    assert isinstance(tracer, Tracer)
    await tracer.record(TraceEvent(step=1, kind="wait"))


def test_annotate_screenshot_draws_dual_markers() -> None:
    base = Screenshot.from_pil(Image.new("RGB", (240, 200), color=(0, 0, 0)))
    ok_img = annotate_screenshot(
        base,
        point=NormalizedPoint(x=0.5, y=0.5),
        planner_point=NormalizedPoint(x=0.3, y=0.5),
        box=NormalizedBox(x1=0.2, y1=0.35, x2=0.65, y2=0.65),
        succeeded=True,
    )
    assert ok_img.size == (240, 200)
    # Succeeded Executed beacon core at (120, 100) is Google Blue (B > R), NOT red!
    ok_px = ok_img.getpixel((120, 100))
    assert isinstance(ok_px, tuple)
    assert ok_px[2] > ok_px[0] and ok_px[2] > 180
    # Planner dashed slate ring area around (72, 100) painted cleanly
    assert ok_img.getpixel((79, 100)) != (0, 0, 0)

    # Failed Executed beacon shifts cleanly to semantic red (R > B).
    fail_img = annotate_screenshot(
        base,
        point=NormalizedPoint(x=0.5, y=0.5),
        succeeded=False,
    )
    fail_px = fail_img.getpixel((120, 100))
    assert isinstance(fail_px, tuple)
    assert fail_px[0] > fail_px[2] and fail_px[0] > 180


def test_annotate_screenshot_uses_floating_corner_pill_for_hidpi() -> None:
    hidpi = Screenshot.from_pil(Image.new("RGB", (2560, 1440), color=(0, 0, 0)))
    annotated = annotate_screenshot(hidpi, label="#001 | [OK] | click", succeeded=True)
    assert annotated.size == (2560, 1440)
    # scale = 1440 / 1080 = 1.333 -> margin ~= 19px; pill sits in top-left corner only.
    assert annotated.getpixel((60, 36)) != (0, 0, 0)
    # Top-right corner remains completely untouched (no full-width black bar).
    assert annotated.getpixel((2500, 36)) == (0, 0, 0)


def test_batch_action_sequence_summary_and_report(tmp_path: Path) -> None:
    run_dir = tmp_path / "batch_run"
    run_dir.mkdir()
    planned = ['click: Search box', 'type_text: "iris"', 'press: enter']
    events = [
        TraceEvent(
            step=1,
            kind="click",
            invocation_id="call_0001",
            api="agent.act",
            goal="Search iris",
            batch=BatchInfo(id="call_0001:p1", index=0, size=3, planned_actions=planned),
            target="Search box",
            point=NormalizedPoint(x=0.3, y=0.2),
            succeeded=True,
            timings=StepTimings(plan_ms=800.0, ground_ms=120.0, act_ms=30.0, total_ms=950.0),
            usage=TokenUsage(input_tokens=1000, output_tokens=80),
        ),
        TraceEvent(
            step=2,
            kind="type_text",
            invocation_id="call_0001",
            api="agent.act",
            goal="Search iris",
            batch=BatchInfo(id="call_0001:p1", index=1, size=3, planned_actions=planned),
            action_args={"text": "iris"},
            point=NormalizedPoint(x=0.3, y=0.2),
            succeeded=True,
            timings=StepTimings(plan_ms=0.0, act_ms=25.0, total_ms=25.0),
        ),
        TraceEvent(
            step=3,
            kind="press",
            invocation_id="call_0001",
            api="agent.act",
            goal="Search iris",
            batch=BatchInfo(id="call_0001:p1", index=2, size=3, planned_actions=planned),
            action_args={"keys": ["enter"]},
            succeeded=True,
            timings=StepTimings(plan_ms=0.0, act_ms=15.0, verify_ms=10.0, total_ms=25.0),
        ),
        TraceEvent(
            step=4,
            kind="finish",
            invocation_id="call_0001",
            api="agent.act",
            goal="Search iris",
            succeeded=True,
            timings=StepTimings(plan_ms=600.0, total_ms=600.0),
        ),
    ]
    with (run_dir / "trace.jsonl").open("w", encoding="utf-8") as fh:
        for ev in events:
            fh.write(ev.model_dump_json() + "\n")

    loaded = load_trace_events(run_dir)
    assert loaded[0].batch is not None
    assert loaded[0].batch.id == "call_0001:p1"
    assert loaded[0].batch.index == 0
    assert loaded[0].batch.size == 3
    assert loaded[2].batch is not None and loaded[2].batch.index == 2
    assert loaded[3].batch is None

    summary = summarize_trace(loaded)
    assert summary["step_count"] == 4
    assert summary["plan_turns"] == 2
    assert summary["batch_count"] == 1
    assert summary["batched_steps"] == 3
    assert summary["saved_plans"] == 2

    md = generate_markdown_summary(run_dir).read_text(encoding="utf-8")
    assert "**Plans:** 2 (−2 batched)" in md

    report_html = generate_trace_report(run_dir).read_text(encoding="utf-8")
    assert "call_0001:p1" in report_html
    assert "Action Sequence" in report_html

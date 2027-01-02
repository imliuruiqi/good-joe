"""Built-in pytest plugin (`agent` / `joe_agent` fixture + failure capture + CI suite report)."""

from __future__ import annotations

import html
import os
import shutil
import time
from collections.abc import Generator, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, get_args

import pytest

from joe.core.config import DriverKind, JoeConfig
from joe.core.types import TraceEvent
from joe.engine.sync import Agent, run_sync
from joe.grounders import create_grounder
from joe.trace import LocalArtifactTracer, NoOpTracer, make_run_name

TraceRetention = Literal["on", "off", "retain-on-failure"]


@dataclass
class _SuiteTestRecord:
    nodeid: str
    name: str
    passed: bool
    duration_s: float
    steps: int
    tokens: int
    report_rel_path: str | None


class _JoeSuiteState:
    def __init__(self, suite_dir: Path, retention: TraceRetention) -> None:
        self.suite_dir = suite_dir
        self.retention = retention
        self.records: list[_SuiteTestRecord] = []


_SUITE_KEY: pytest.StashKey[_JoeSuiteState] = pytest.StashKey()


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register `--joe-*` CLI options on pytest."""
    driver_choices = list(get_args(DriverKind))
    group = parser.getgroup("joe", "Joe pure-vision GUI testing options")
    group.addoption(
        "--joe-driver",
        action="store",
        default=None,
        choices=driver_choices,
        help=f"Override Joe driver backend ({' | '.join(driver_choices)}).",
    )
    group.addoption(
        "--joe-adb-serial",
        action="store",
        default=None,
        help="Android ADB device serial when using --joe-driver=android.",
    )
    group.addoption(
        "--joe-adb-port",
        action="store",
        type=int,
        default=None,
        help="Custom ADB server port (e.g. 5038 if 5037 is occupied on Windows).",
    )
    group.addoption(
        "--joe-dry-run",
        action="store_true",
        default=False,
        help="Run Joe agent in dry-run mode (Plan + Ground + Trace without injecting input).",
    )
    group.addoption(
        "--joe-no-grounder",
        action="store_true",
        default=False,
        help="Disable dedicated Grounder (single-model Vision Planner direct coordinates).",
    )
    group.addoption(
        "--joe-trace",
        action="store",
        default="retain-on-failure",
        choices=["on", "off", "retain-on-failure"],
        help="Trace retention policy: on | off | retain-on-failure (default).",
    )
    group.addoption(
        "--joe-trace-dir",
        action="store",
        default=".joe_traces",
        help="Root directory for Joe pytest trace artifacts (default: .joe_traces).",
    )


def pytest_configure(config: pytest.Config) -> None:
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    root = Path(str(config.getoption("--joe-trace-dir")))
    retention_raw = str(config.getoption("--joe-trace"))
    retention: TraceRetention
    if retention_raw == "on":
        retention = "on"
    elif retention_raw == "off":
        retention = "off"
    else:
        retention = "retain-on-failure"
    config.stash[_SUITE_KEY] = _JoeSuiteState(
        suite_dir=root / f"suite_{stamp}",
        retention=retention,
    )


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_runtest_makereport(
    item: pytest.Item, call: pytest.CallInfo[Any]
) -> Generator[None, Any, None]:
    _ = call
    outcome = yield
    report = outcome.get_result()
    setattr(item, f"_joe_rep_{report.when}", report)


def _render_suite_html(records: list[_SuiteTestRecord]) -> str:
    passed = sum(1 for r in records if r.passed)
    failed = len(records) - passed
    total_s = sum(r.duration_s for r in records)
    total_tok = sum(r.tokens for r in records)
    rows: list[str] = []
    for rec in records:
        badge = (
            '<span class="pill pass">PASS</span>'
            if rec.passed
            else '<span class="pill fail">FAIL</span>'
        )
        link = (
            f'<a href="{html.escape(rec.report_rel_path)}">Open Trace</a>'
            if rec.report_rel_path
            else '<span class="muted">—</span>'
        )
        rows.append(
            f"<tr><td>{badge}</td><td><code>{html.escape(rec.nodeid)}</code></td>"
            f"<td>{rec.steps}</td><td>{rec.duration_s:.2f}s</td>"
            f"<td>{rec.tokens:,}</td><td>{link}</td></tr>"
        )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8" />
<title>Joe Pytest Suite Report</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 2rem; color: #1b1f23; }}
  h1 {{ margin: 0 0 0.5rem 0; font-size: 1.5rem; }}
  .kpis {{ display: flex; gap: 1rem; margin: 1rem 0 1.5rem 0; flex-wrap: wrap; }}
  .kpi {{ background: #f6f8fa; border: 1px solid #d0d7de; border-radius: 10px;
          padding: 0.75rem 1rem; min-width: 120px; }}
  .kpi b {{ display: block; font-size: 1.25rem; }}
  table {{ width: 100%; border-collapse: collapse; }}
  th, td {{ border-bottom: 1px solid #e5e7eb; padding: 0.6rem 0.75rem; text-align: left; }}
  th {{ background: #f6f8fa; }}
  .pill {{ padding: 0.15rem 0.5rem; border-radius: 999px; font-weight: 600; font-size: 0.8rem; }}
  .pass {{ background: #dafbe1; color: #116329; }}
  .fail {{ background: #ffebe9; color: #cf222e; }}
  .muted {{ color: #6e7781; }}
</style></head><body>
<h1>Joe Pytest Suite Report</h1>
<div class="kpis">
  <div class="kpi"><span>Total</span><b>{len(records)}</b></div>
  <div class="kpi"><span>Passed</span><b>{passed}</b></div>
  <div class="kpi"><span>Failed</span><b>{failed}</b></div>
  <div class="kpi"><span>Duration</span><b>{total_s:.2f}s</b></div>
  <div class="kpi"><span>Tokens</span><b>{total_tok:,}</b></div>
</div>
<table>
  <thead><tr><th>Status</th><th>Test</th><th>Steps</th><th>Time</th>
  <th>Tokens</th><th>Trace</th></tr></thead>
  <tbody>{"".join(rows)}</tbody>
</table>
</body></html>
"""


def _render_suite_markdown(records: list[_SuiteTestRecord]) -> str:
    passed = sum(1 for r in records if r.passed)
    failed = len(records) - passed
    lines = [
        "## Joe GUI Test Suite Summary",
        "",
        f"- **Total**: {len(records)} | **Passed**: {passed} | **Failed**: {failed}",
        "",
        "| Status | Test | Steps | Time | Tokens |",
        "| :---: | :--- | ---: | ---: | ---: |",
    ]
    for rec in records:
        icon = "PASS" if rec.passed else "FAIL"
        lines.append(
            f"| {icon} | `{rec.nodeid}` | {rec.steps} | {rec.duration_s:.2f}s | {rec.tokens:,} |"
        )
    return "\n".join(lines) + "\n"


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    _ = exitstatus
    state = session.config.stash.get(_SUITE_KEY, None)
    if state is None or not state.records:
        return

    if state.retention != "off":
        state.suite_dir.mkdir(parents=True, exist_ok=True)
        (state.suite_dir / "suite_report.html").write_text(
            _render_suite_html(state.records),
            encoding="utf-8",
        )

    gh_summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if gh_summary:
        with Path(gh_summary).open("a", encoding="utf-8") as fp:
            fp.write("\n" + _render_suite_markdown(state.records))


@pytest.fixture
def agent(request: pytest.FixtureRequest) -> Iterator[Agent]:
    """Per-test stateful Joe `Agent` with automatic trace capture and failure screenshots."""
    cfg_opt = request.config
    state = cfg_opt.stash[_SUITE_KEY]

    updates: dict[str, Any] = {}
    driver_opt = cfg_opt.getoption("--joe-driver")
    if driver_opt is not None:
        resolved_driver: DriverKind = driver_opt
        updates["driver_kind"] = resolved_driver
    adb_serial = cfg_opt.getoption("--joe-adb-serial")
    if adb_serial is not None:
        updates["adb_serial"] = str(adb_serial)
    adb_port = cfg_opt.getoption("--joe-adb-port")
    if adb_port is not None:
        updates["adb_server_port"] = int(adb_port)
    if cfg_opt.getoption("--joe-dry-run"):
        updates["dry_run"] = True

    cfg = JoeConfig()
    if updates:
        cfg = cfg.model_copy(update=updates)

    use_grounder = not bool(cfg_opt.getoption("--joe-no-grounder"))
    run_name = make_run_name(request.node.name)
    tracer: LocalArtifactTracer | NoOpTracer = (
        LocalArtifactTracer(state.suite_dir, run_name=run_name)
        if state.retention != "off"
        else NoOpTracer()
    )

    inst = Agent(
        grounder=create_grounder(cfg) if use_grounder else None,
        vision=cfg.vision_model,
        cache=cfg.cache_dir if use_grounder else None,
        tracer=tracer,
        experience=cfg.experience_dir,
        config=cfg,
    )

    t0 = time.perf_counter()
    try:
        yield inst
    finally:
        elapsed_s = time.perf_counter() - t0
        rep_call = getattr(request.node, "_joe_rep_call", None)
        passed = bool(rep_call is None or rep_call.passed)
        total_tokens = sum(
            step.usage.total_tokens for step in inst.history if step.usage is not None
        )
        run_dir = inst.trace_run_dir

        # Capture a final failure screenshot into the trace before closing.
        if not passed and isinstance(tracer, LocalArtifactTracer):
            try:
                shot = inst.screenshot()
                run_sync(
                    tracer.record(
                        TraceEvent(
                            step=len(inst.history) + 1,
                            kind="expect",
                            api="pytest.failure",
                            target=request.node.name,
                            succeeded=False,
                            error=str(getattr(rep_call, "longreprtext", "Test failed"))[:500],
                        ),
                        screenshot=shot,
                    )
                )
            except Exception:
                pass

        inst.close()

        report_rel: str | None = None
        if run_dir is not None:
            keep_trace = state.retention == "on" or (
                state.retention == "retain-on-failure" and not passed
            )
            if keep_trace:
                report_file = run_dir / "report.html"
                if report_file.exists():
                    report_rel = f"{run_dir.name}/report.html"
            else:
                shutil.rmtree(run_dir, ignore_errors=True)

        state.records.append(
            _SuiteTestRecord(
                nodeid=request.node.nodeid,
                name=request.node.name,
                passed=passed,
                duration_s=elapsed_s,
                steps=len(inst.history),
                tokens=total_tokens,
                report_rel_path=report_rel,
            )
        )


@pytest.fixture
def joe_agent(agent: Agent) -> Agent:
    """Explicit alias for the `agent` fixture when tests already use `agent` for another object."""
    return agent

"""Unit tests for the ergonomic SDK (`iris.open`, `.expect()`, `agent.app`, `iris.testing`)."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import BaseModel
from pytest_mock import MockerFixture

import iris
from iris.core.errors import ExpectationFailedError
from iris.core.types import ActionResult, PlannedAction
from iris.testing import FakeDriver, FakeVisionProvider, fake_agent
from iris.testing.pytest_plugin import (
    _render_suite_html,
    _render_suite_markdown,
    _SuiteTestRecord,
)


class _Price(BaseModel):
    total: float


def test_result_expect_chaining_passes_context_and_returns_result() -> None:
    with fake_agent(
        see=[True, True],
        plans=[PlannedAction(action="finish", reasoning="Done", final_answer="42")],
        extract=[{"total": 42.0}],
    ) as agent:
        vision = agent.async_agent.primitives.vision
        assert isinstance(vision, FakeVisionProvider)

        click_res = agent.click("Submit button").expect("Success toast is visible")
        assert click_res.succeeded is True
        assert "Submit button" in vision.see_conditions[0]
        assert "Success toast is visible" in vision.see_conditions[0]

        task_res = agent.act("Compute total", output_schema=_Price).expect("Total is 42")
        assert isinstance(task_res.output, _Price)
        assert task_res.output.total == 42.0
        assert "Compute total" in vision.see_conditions[1]


def test_result_expect_raises_when_condition_false_or_unbound() -> None:
    with pytest.raises(ExpectationFailedError, match="bound"):
        ActionResult(kind="click", succeeded=True).expect("Anything")

    with (
        fake_agent(see=[False]) as agent,
        pytest.raises(ExpectationFailedError),
    ):
        agent.type("256*128", clear=True, enter=True).expect("Display shows 32,768")


def test_agent_type_shorthand_sends_clear_and_enter() -> None:
    with fake_agent() as agent:
        driver = agent.async_agent.primitives.driver
        assert isinstance(driver, FakeDriver)

        res = agent.type("hello", clear=True, enter=True)
        assert res.succeeded is True
        assert [name for name, _ in driver.events] == ["press", "press", "type_text", "press"]
        assert driver.events[-1][1]["keys"] == ["enter"]


def test_agent_app_context_manager_waits_focuses_and_cleans_up_on_error(
    mocker: MockerFixture,
) -> None:
    launch_mock = mocker.patch(
        "iris.engine.sync.launch_app",
        return_value={"launched": "calc.exe", "method": "process", "pid": 123},
    )
    mocker.patch("iris.engine.sync.get_window_rect", return_value=(0, 0, 400, 500))
    mocker.patch("iris.engine.sync.is_process_running", return_value=True)
    focus_mock = mocker.patch("iris.engine.sync.focus_window", return_value="Calculator")
    close_mock = mocker.patch("iris.engine.sync.close_process", return_value=True)

    with (
        fake_agent() as agent,
        pytest.raises(RuntimeError, match="boom"),
        agent.app("calc.exe", process="CalculatorApp.exe", title="Calculator", timeout_s=1.0),
    ):
        raise RuntimeError("boom")

    launch_mock.assert_called_once_with("calc.exe", args=())
    focus_mock.assert_called_once_with("Calculator")
    close_mock.assert_called_once_with("CalculatorApp.exe", force=False)


def test_agent_constructor_run_name_and_trace_dir(tmp_path: Path) -> None:
    assert iris.Iris is iris.Agent
    with iris.Iris(
        run_name="sdk_test_run",
        driver=FakeDriver(),
        use_grounder=False,
        tracer=tmp_path,
    ) as agent:
        assert agent.trace_run_dir == tmp_path / "sdk_test_run"


def test_suite_report_html_and_markdown_renderers() -> None:
    records = [
        _SuiteTestRecord(
            nodeid="tests/test_a.py::test_pass",
            name="test_pass",
            passed=True,
            duration_s=1.25,
            steps=3,
            tokens=1200,
            report_rel_path="run_pass/report.html",
        ),
        _SuiteTestRecord(
            nodeid="tests/test_a.py::test_fail",
            name="test_fail",
            passed=False,
            duration_s=2.5,
            steps=4,
            tokens=2400,
            report_rel_path="run_fail/report.html",
        ),
    ]
    html_out = _render_suite_html(records)
    assert "Iris Pytest Suite Report" in html_out
    assert "run_fail/report.html" in html_out
    assert "3,600" in html_out

    md_out = _render_suite_markdown(records)
    assert "| PASS | `tests/test_a.py::test_pass`" in md_out
    assert "| FAIL | `tests/test_a.py::test_fail`" in md_out

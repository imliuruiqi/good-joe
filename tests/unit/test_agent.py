"""Unit tests for SlidingWindowMemory, AsyncAgent, sync Agent, and act() using pytest-mock."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from typer.testing import CliRunner

from iris.cache import VisualPatchCache
from iris.cli.app import app as cli_app
from iris.core.config import IrisConfig
from iris.core.errors import (
    ActionDeniedError,
    FailSafeTriggeredError,
    GroundingError,
    MaxStepsExceededError,
    VisionError,
)
from iris.core.types import (
    ActionResult,
    GroundingResult,
    NormalizedBox,
    NormalizedPoint,
    PlannedAction,
    StepRecord,
    TokenUsage,
)
from iris.engine import Agent, AsyncAgent, SlidingWindowMemory
from iris.grounders import CachingGrounder
from tests.unit.conftest import DriverFactory, GrounderFactory, VisionFactory, make_screenshot


def test_sliding_window_memory_bounds_screenshots_but_keeps_all_steps() -> None:
    mem = SlidingWindowMemory(max_recent_screenshots=2)
    for idx in range(1, 5):
        mem.record(
            StepRecord(step_index=idx, result=ActionResult(kind="wait")),
            screenshot=make_screenshot((idx * 20, idx * 20, idx * 20)),
        )
    steps_before = mem.steps
    shots_before = mem.recent_screenshots
    assert len(steps_before) == 4
    assert len(shots_before) == 2

    mem.clear()
    assert mem.steps == ()
    assert mem.recent_screenshots == ()


async def test_stateful_agent_passes_prior_click_history_into_act(
    make_driver: DriverFactory,
    make_grounder: GrounderFactory,
    make_vision: VisionFactory,
) -> None:
    driver = make_driver(
        [
            make_screenshot((240, 240, 240)),
            make_screenshot((240, 240, 240)),
            make_screenshot((240, 240, 240)),
            make_screenshot((100, 200, 100)),
        ]
    )
    grounder = make_grounder(NormalizedPoint(x=0.6, y=0.4))
    planner = make_vision(
        plans=[
            PlannedAction(
                action="type_text",
                reasoning="Type query into search box",
                target_description="Search input box",
                text="iris automation",
                expected_outcome="Search box shows text",
            ),
            PlannedAction(
                action="finish",
                reasoning="Search query typed successfully",
                final_answer="Typed 'iris automation'",
            ),
        ]
    )
    agent = AsyncAgent(driver, grounder=grounder, vision=planner)

    await agent.click("Settings icon")
    assert len(agent.history) == 1

    result = await agent.act("Search for iris automation", max_steps=5)
    assert result.succeeded is True
    assert result.summary == "Typed 'iris automation'"
    assert len(result.steps) == 1
    assert planner.plan_step.await_count == 2

    first_plan_history = planner.plan_step.await_args_list[0].args[2]
    second_plan_history = planner.plan_step.await_args_list[1].args[2]
    assert len(first_plan_history) == 1
    assert first_plan_history[0].result.target == "Settings icon"
    assert len(second_plan_history) == 2
    assert second_plan_history[1].result.kind == "type_text"
    driver.type_text.assert_awaited_once_with("iris automation", paste=False, interval_s=0.0)


async def test_act_on_no_change_invokes_verifier_and_invalidates_cache(
    tmp_path: Path,
    make_driver: DriverFactory,
    make_grounder: GrounderFactory,
    make_vision: VisionFactory,
) -> None:
    driver = make_driver([make_screenshot(draw_button=True)])
    raw_grounder = make_grounder(NormalizedPoint(x=0.5, y=0.5))
    cached = CachingGrounder(raw_grounder, VisualPatchCache(tmp_path))
    planner = make_vision(
        plans=[
            PlannedAction(
                action="click",
                reasoning="Click red button",
                target_description="Red button",
                expected_outcome="Modal opens",
            ),
            PlannedAction(action="finish", reasoning="Done", final_answer="Finished"),
        ],
        verify_result=(False, "Modal did not open"),
    )
    agent = AsyncAgent(
        driver,
        grounder=cached,
        vision=planner,
        config=IrisConfig(verification_policy="on_no_change"),
    )

    await agent.click("Red button")
    assert raw_grounder.locate.await_count == 1

    res = await agent.act("Open modal", max_steps=4)
    assert res.succeeded is True
    planner.verify_step.assert_awaited_once()
    assert res.steps[0].result.grounding_source == "cache"
    assert res.steps[0].verified is False
    assert res.steps[0].verification_reason == "Modal did not open"

    await agent.click("Red button")
    assert raw_grounder.locate.await_count == 2


async def test_act_recovers_from_grounding_error_then_succeeds(
    make_driver: DriverFactory,
    make_grounder: GrounderFactory,
    make_vision: VisionFactory,
) -> None:
    driver = make_driver(
        [
            make_screenshot((240, 240, 240)),
            make_screenshot((240, 240, 240)),
            make_screenshot((240, 240, 240)),
            make_screenshot((120, 220, 120)),
        ]
    )
    grounder = make_grounder(
        side_effect=[
            GroundingError("Could not find 'Ambiguous icon'"),
            GroundingResult(point=NormalizedPoint(x=0.5, y=0.5), source="model"),
        ]
    )
    planner = make_vision(
        plans=[
            PlannedAction(
                action="click",
                reasoning="Try first description",
                target_description="Ambiguous icon",
            ),
            PlannedAction(
                action="click",
                reasoning="Rephrase after grounding miss",
                target_description="Green Save button top-right",
            ),
            PlannedAction(action="finish", reasoning="Saved"),
        ]
    )
    agent = AsyncAgent(driver, grounder=grounder, vision=planner)
    res = await agent.act("Save document", max_steps=5)

    assert res.succeeded is True
    assert len(res.steps) == 2
    assert res.steps[0].result.succeeded is False
    assert res.steps[1].result.succeeded is True
    assert planner.plan_step.await_args_list[1].args[2][0].result.succeeded is False


async def test_act_aborts_on_consecutive_failures_and_propagates_fatal_errors(
    make_driver: DriverFactory,
    make_grounder: GrounderFactory,
    make_vision: VisionFactory,
    deny_hook: MagicMock,
) -> None:
    planner = make_vision(
        plans=[PlannedAction(action="click", reasoning="try", target_description="ghost")]
    )
    failing_grounder = make_grounder(side_effect=GroundingError("not found"))
    agent = AsyncAgent(make_driver(), grounder=failing_grounder, vision=planner)

    res = await agent.act("Click ghost", max_steps=10, max_consecutive_failures=2)
    assert res.succeeded is False
    assert "consecutive" in res.summary
    assert len(res.steps) == 2

    # FailSafeTriggeredError propagates immediately
    fs_driver = make_driver()
    fs_driver.click.side_effect = FailSafeTriggeredError("Cursor in top-left corner")
    fs_agent = AsyncAgent(fs_driver, grounder=make_grounder(), vision=planner)
    with pytest.raises(FailSafeTriggeredError):
        await fs_agent.act("Anything", max_steps=3)

    # ActionDeniedError propagates immediately
    denied_agent = AsyncAgent(
        make_driver(),
        grounder=make_grounder(),
        vision=planner,
        confirmation_hook=deny_hook,
    )
    with pytest.raises(ActionDeniedError):
        await denied_agent.act("Dangerous op", max_steps=3)


async def test_act_max_steps_behavior_and_missing_vision_error(
    make_driver: DriverFactory,
    make_grounder: GrounderFactory,
    make_vision: VisionFactory,
) -> None:
    planner = make_vision(
        plans=[PlannedAction(action="wait", reasoning="still loading", wait_seconds=0.0)]
    )
    agent = AsyncAgent(make_driver(), grounder=make_grounder(), vision=planner)

    res = await agent.act("Wait forever", max_steps=2, raise_on_max_steps=False)
    assert res.succeeded is False
    assert len(res.steps) == 2

    with pytest.raises(MaxStepsExceededError):
        await agent.act("Wait forever", max_steps=2, raise_on_max_steps=True)

    no_vision_agent = AsyncAgent(make_driver(), grounder=make_grounder())
    with pytest.raises(VisionError):
        await no_vision_agent.act("Cannot plan without vision")


def test_sync_agent_and_cli_act_command(
    make_driver: DriverFactory,
    make_grounder: GrounderFactory,
    make_vision: VisionFactory,
) -> None:
    planner = make_vision(
        plans=[PlannedAction(action="finish", reasoning="Already done", final_answer="All set")]
    )
    agent = Agent(driver=make_driver(), grounder=make_grounder(), vision=planner)
    agent.press("enter")
    res = agent.act("Confirm", max_steps=3)
    assert res.succeeded is True
    assert res.summary == "All set"
    assert len(agent.history) == 1

    runner = CliRunner()
    help_res = runner.invoke(cli_app, ["act", "--help"])
    assert help_res.exit_code == 0
    assert "--max-steps" in help_res.stdout
    assert "--no-grounder" in help_res.stdout


async def test_act_single_model_mode_uses_planner_box_without_grounder(
    make_driver: DriverFactory,
    make_vision: VisionFactory,
) -> None:
    driver = make_driver([make_screenshot((240, 240, 240)), make_screenshot((100, 220, 100))])
    planner = make_vision(
        plans=[
            PlannedAction(
                action="click",
                reasoning="Click submit directly using planner box",
                target_description="Submit button",
                target_box=NormalizedBox(x1=0.4, y1=0.4, x2=0.6, y2=0.6),
                usage=TokenUsage(input_tokens=1200, output_tokens=80, thoughts_tokens=30),
            ),
            PlannedAction(
                action="finish",
                reasoning="Submitted",
                final_answer="Done",
                usage=TokenUsage(input_tokens=1100, output_tokens=40),
            ),
        ]
    )
    # grounder=None -> single-model direct grounding mode!
    agent = AsyncAgent(driver, grounder=None, vision=planner)
    res = await agent.act("Submit form", max_steps=4)

    assert res.succeeded is True
    assert len(res.steps) == 1
    assert res.steps[0].result.grounding_source == "direct"
    assert res.steps[0].result.point is not None
    assert res.steps[0].result.point.x == pytest.approx(0.5)
    assert res.steps[0].result.point.y == pytest.approx(0.5)
    assert res.total_usage.input_tokens == 2300
    assert res.total_usage.output_tokens == 120
    assert res.total_usage.thoughts_tokens == 30
    driver.click.assert_awaited_once()


async def test_act_dual_model_records_planner_grounder_drift_px(
    make_driver: DriverFactory,
    make_grounder: GrounderFactory,
    make_vision: VisionFactory,
) -> None:
    # 400x300 screenshot: planner=(0.5, 0.5) -> (200, 150), grounder=(0.525, 0.5) -> (210, 150)
    driver = make_driver([make_screenshot((240, 240, 240)), make_screenshot((120, 200, 120))])
    grounder = make_grounder(NormalizedPoint(x=0.525, y=0.5))
    planner = make_vision(
        plans=[
            PlannedAction(
                action="click",
                reasoning="Click red button",
                target_description="Red button",
                target_box=NormalizedBox(x1=0.45, y1=0.45, x2=0.55, y2=0.55),
                usage=TokenUsage(input_tokens=1300, output_tokens=60),
            ),
            PlannedAction(action="finish", reasoning="Done"),
        ]
    )
    agent = AsyncAgent(driver, grounder=grounder, vision=planner)
    res = await agent.act("Click button", max_steps=4)

    assert res.succeeded is True
    step = res.steps[0]
    assert step.result.grounding_source == "model"
    assert step.result.planner_point is not None
    assert step.result.planner_grounder_delta_px is not None
    assert step.result.planner_grounder_delta_px == pytest.approx(10.0, abs=1.0)
    assert step.timings is not None
    assert step.timings.total_ms >= 0.0

"""Unit tests for semantic Experience Memory (`LocalExperienceStore` & Agent integration)."""

from __future__ import annotations

from pathlib import Path

import pytest

from iris.cache import (
    LocalExperienceStore,
    NoOpExperienceStore,
    compute_goal_similarity,
    format_experiences_for_prompt,
)
from iris.core.config import IrisConfig
from iris.core.protocols import ExperienceStore
from iris.core.types import ExperienceRecord, ExperienceStep, NormalizedPoint, PlannedAction
from iris.engine.agent import AsyncAgent
from tests.unit.conftest import DriverFactory, GrounderFactory, VisionFactory, make_screenshot


def test_bilingual_goal_similarity_en_and_cjk() -> None:
    assert compute_goal_similarity(
        "Open Android Settings and tap Battery",
        "Open Settings and enter Battery page",
    ) > 0.45
    assert compute_goal_similarity(
        "打开设置并进入电池页面",
        "打开Android设置进入电池",
    ) > 0.45
    assert compute_goal_similarity("Open Calculator", "Play Overcooked 2") == 0.0


@pytest.mark.asyncio
async def test_local_experience_store_persistence_dedup_and_driver_filter(tmp_path: Path) -> None:
    store = LocalExperienceStore(tmp_path / "exp")
    assert isinstance(store, ExperienceStore)

    rec1 = ExperienceRecord(
        goal="Open Settings and tap Battery",
        driver_name="AndroidDriver",
        steps=[
            ExperienceStep(action="scroll", scroll_delta_y=-3),
            ExperienceStep(action="click", target_description="Battery"),
        ],
        summary="Battery page opened",
    )
    await store.store(rec1)
    # Storing same goal increments success_count instead of duplicating
    await store.store(rec1)

    reloaded = LocalExperienceStore(tmp_path / "exp")
    hits = await reloaded.retrieve("Open Settings Battery", driver_name="AndroidDriver")
    assert len(hits) == 1
    assert hits[0].success_count == 2
    assert len(hits[0].steps) == 2

    # Driver filter excludes mismatched platforms
    assert await reloaded.retrieve("Open Settings Battery", driver_name="WindowsDriver") == []

    prompt_hint = format_experiences_for_prompt(hits)
    assert "scroll(-3)" in prompt_hint
    assert "click('Battery')" in prompt_hint

    await reloaded.clear()
    assert await reloaded.retrieve("Open Settings Battery", driver_name="AndroidDriver") == []


@pytest.mark.asyncio
async def test_noop_experience_store_protocol() -> None:
    store = NoOpExperienceStore()
    assert isinstance(store, ExperienceStore)
    await store.store(ExperienceRecord(goal="x"))
    assert await store.retrieve("x") == []
    await store.clear()


@pytest.mark.asyncio
async def test_agent_act_stores_and_reuses_experience_memory(
    make_driver: DriverFactory,
    make_grounder: GrounderFactory,
    make_vision: VisionFactory,
    tmp_path: Path,
) -> None:
    exp_dir = tmp_path / "exp_mem"
    driver = make_driver([make_screenshot((200, 200, 200)), make_screenshot((40, 40, 40))])
    grounder = make_grounder(NormalizedPoint(x=0.5, y=0.5))
    vision = make_vision(
        plans=[
            PlannedAction(
                action="click",
                reasoning="Tap Battery",
                target_description="Battery row",
                expected_outcome="Battery page opens",
            ),
            PlannedAction(action="finish", reasoning="Done", final_answer="Opened Battery"),
        ]
    )

    agent1 = AsyncAgent(
        driver=driver,
        grounder=grounder,
        vision=vision,
        config=IrisConfig(experience_dir=exp_dir),
    )
    res1 = await agent1.act("Open Settings and tap Battery", max_steps=4)
    assert res1.succeeded is True

    # Second run on a fresh Agent with a similar goal retrieves the saved trajectory into plan_step!
    vision2 = make_vision(
        plans=[PlannedAction(action="finish", reasoning="Already open", final_answer="ok")]
    )
    agent2 = AsyncAgent(
        driver=driver,
        grounder=grounder,
        vision=vision2,
        config=IrisConfig(experience_dir=exp_dir),
    )
    res2 = await agent2.act("Open Android Settings Battery page", max_steps=3)
    assert res2.succeeded is True
    passed_goal = vision2.plan_step.await_args.args[0]
    assert "Relevant past successful trajectories" in passed_goal
    assert "click('Battery row')" in passed_goal

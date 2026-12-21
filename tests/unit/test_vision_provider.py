"""Unit tests for PydanticAIVisionProvider using pydantic-ai TestModel."""

from __future__ import annotations

from PIL import Image
from pydantic import BaseModel
from pydantic_ai.models.test import TestModel

from iris.core.protocols import VisionProvider
from iris.core.types import Screenshot
from iris.vision import PydanticAIVisionProvider


class _OrderSummary(BaseModel):
    total: float
    currency: str


async def test_pydantic_ai_vision_provider_see_extract_plan_verify() -> None:
    shot = Screenshot.from_pil(Image.new("RGB", (800, 600), color=(255, 255, 255)))

    see_provider = PydanticAIVisionProvider(
        TestModel(custom_output_args={"satisfied": True, "reason": "Login button visible"})
    )
    assert isinstance(see_provider, VisionProvider)
    satisfied, reason = await see_provider.see(shot, "Login button is visible")
    assert satisfied is True
    assert "Login" in reason

    extract_provider = PydanticAIVisionProvider(
        TestModel(custom_output_args={"total": 42.5, "currency": "USD"})
    )
    order = await extract_provider.extract(shot, "Extract total", _OrderSummary)
    assert order == _OrderSummary(total=42.5, currency="USD")

    plan_provider = PydanticAIVisionProvider(
        TestModel(
            custom_output_args={
                "action": "click",
                "reasoning": "Need to submit form",
                "target_description": "Blue Submit button at bottom right",
                "target_box": {"ymin": 400, "xmin": 500, "ymax": 600, "xmax": 700},
                "expected_outcome": "Confirmation toast appears",
            }
        )
    )
    plan = await plan_provider.plan_step("Submit the form", shot, [], [])
    assert plan.action == "click"
    assert plan.target_description == "Blue Submit button at bottom right"
    assert plan.target_box is not None
    assert plan.planner_point is not None
    assert plan.planner_point.x == 0.6
    assert plan.planner_point.y == 0.5
    assert plan.usage is not None

    verify_provider = PydanticAIVisionProvider(
        TestModel(custom_output_args={"succeeded": True, "reason": "Toast appeared"})
    )
    ok, v_reason = await verify_provider.verify_step("Toast appears", shot, shot)
    assert ok is True
    assert v_reason == "Toast appeared"

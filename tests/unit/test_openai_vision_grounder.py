"""Unit tests for OpenAIVisionGrounder (Holo1.5/2, UI-Venus, Qwen-VL, llama.cpp)."""

from __future__ import annotations

import json

import httpx
import pytest
from PIL import Image

from iris.core.errors import GroundingError
from iris.core.protocols import Grounder
from iris.core.types import Screenshot
from iris.grounders import OpenAIVisionGrounder
from iris.grounders.openai_vision import parse_grounding_xy


def test_parse_grounding_xy_variants() -> None:
    assert parse_grounding_xy("Click(512, 288)") == (512.0, 288.0)
    assert parse_grounding_xy('{"x": 250, "y": 750}') == (250.0, 750.0)
    assert parse_grounding_xy("<think>Locate button</think>\n[400, 600]") == (400.0, 600.0)
    assert parse_grounding_xy('{"bbox_2d": [100, 200, 300, 400]}') == (200.0, 300.0)
    assert parse_grounding_xy("no coordinates here") is None


async def test_openai_vision_grounder_holo15_pixel_coords() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal captured
        captured = json.loads(request.content.decode("utf-8"))
        # 1920x1080 resized to max_image_size=1024 -> 1024x576; center is (512, 288)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Click(512, 288)"}}]},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        grounder = OpenAIVisionGrounder(
            "http://localhost:8080/v1",
            model="Hcompany/Holo1.5-3B",
            preset="holo15",
            max_image_size=1024,
            client=client,
        )
        assert isinstance(grounder, Grounder)

        shot = Screenshot.from_pil(Image.new("RGB", (1920, 1080), color=(20, 20, 20)))
        res = await grounder.locate(shot, "Save button")

    assert captured["model"] == "Hcompany/Holo1.5-3B"
    assert res.point.x == pytest.approx(0.5, abs=1e-3)
    assert res.point.y == pytest.approx(0.5, abs=1e-3)
    assert res.source == "model"


async def test_openai_vision_grounder_norm1000_and_infeasible_error() -> None:
    def ok_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "[250, 750]"}}]},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(ok_handler)) as client:
        grounder = OpenAIVisionGrounder(
            "http://localhost:8080",
            model="inclusionAI/UI-Venus-1.5-2B",
            preset="ui_venus",
            client=client,
        )
        shot = Screenshot.from_pil(Image.new("RGB", (1920, 1080)))
        res = await grounder.locate(shot, "search icon")
    assert res.point.x == pytest.approx(0.25, abs=1e-3)
    assert res.point.y == pytest.approx(0.75, abs=1e-3)

    def missing_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "[-1, -1]"}}]},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(missing_handler)) as client:
        grounder = OpenAIVisionGrounder(
            "http://localhost:8080/v1",
            preset="ui_venus",
            client=client,
        )
        shot = Screenshot.from_pil(Image.new("RGB", (800, 600)))
        with pytest.raises(GroundingError, match="not found"):
            await grounder.locate(shot, "nonexistent button")

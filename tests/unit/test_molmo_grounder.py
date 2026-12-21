"""Unit tests for MolmoPointHttpGrounder coordinate mapping and error handling."""

from __future__ import annotations

import json

import httpx
import pytest
from PIL import Image

from iris.core.errors import GroundingError
from iris.core.protocols import Grounder
from iris.core.types import NormalizedPoint, Screenshot
from iris.grounders import MolmoPointHttpGrounder


async def test_molmo_grounder_normalizes_resized_coordinates() -> None:
    captured_payload: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal captured_payload
        captured_payload = json.loads(request.content.decode("utf-8"))
        # For a 2560x1440 screenshot resized to max_image_size=1024 -> 1024x576
        # Center of 1024x576 is (512.0, 288.0)
        return httpx.Response(
            200,
            json={
                "generated_text": "<points>button</points>",
                "points": [[1.0, 0.0, 512.0, 288.0]],
                "full_time_seconds": 0.42,
                "preprocess_time_seconds": 0.02,
                "infer_time_seconds": 0.40,
                "postprocess_time_seconds": 0.00,
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        grounder = MolmoPointHttpGrounder(
            "http://molmo.test",
            max_image_size=1024,
            client=client,
        )
        assert isinstance(grounder, Grounder)

        shot = Screenshot.from_pil(Image.new("RGB", (2560, 1440), color=(30, 30, 30)))
        res = await grounder.locate(shot, "the center button")

    assert captured_payload["prompt"] == "Point to the center button"
    assert res.source == "model"
    assert res.point.x == pytest.approx(0.5, abs=1e-3)
    assert res.point.y == pytest.approx(0.5, abs=1e-3)


async def test_molmo_grounder_uses_hint_to_disambiguate_multiple_points() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "generated_text": "<points>icons</points>",
                "points": [
                    [1.0, 0.0, 100.0, 100.0],  # (0.1, 0.1)
                    [2.0, 0.0, 900.0, 900.0],  # (0.9, 0.9)
                ],
                "full_time_seconds": 0.2,
                "preprocess_time_seconds": 0.01,
                "infer_time_seconds": 0.19,
                "postprocess_time_seconds": 0.0,
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        grounder = MolmoPointHttpGrounder("http://molmo.test", max_image_size=1000, client=client)
        shot = Screenshot.from_pil(Image.new("RGB", (1000, 1000)))
        res = await grounder.locate(
            shot,
            "icon",
            hint=NormalizedPoint(x=0.85, y=0.88),
        )

    assert res.point.x == pytest.approx(0.9, abs=1e-3)
    assert res.point.y == pytest.approx(0.9, abs=1e-3)


async def test_molmo_grounder_raises_on_empty_or_http_error() -> None:
    def empty_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"generated_text": "none", "points": []})

    async with httpx.AsyncClient(transport=httpx.MockTransport(empty_handler)) as client:
        grounder = MolmoPointHttpGrounder("http://molmo.test", client=client)
        shot = Screenshot.from_pil(Image.new("RGB", (400, 300)))
        with pytest.raises(GroundingError, match="no points"):
            await grounder.locate(shot, "missing button")

    def error_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="Model loading")

    async with httpx.AsyncClient(transport=httpx.MockTransport(error_handler)) as client:
        grounder = MolmoPointHttpGrounder("http://molmo.test", client=client)
        shot = Screenshot.from_pil(Image.new("RGB", (400, 300)))
        with pytest.raises(GroundingError, match="503"):
            await grounder.locate(shot, "button")

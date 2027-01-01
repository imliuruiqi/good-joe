"""Unit tests for MolmoPointHttpGrounder coordinate mapping and error handling."""

from __future__ import annotations

import json

import httpx
import pytest
from PIL import Image

from joe.core.errors import GroundingError
from joe.core.protocols import Grounder
from joe.core.types import NormalizedPoint, Screenshot
from joe.grounders import MolmoPointHttpGrounder


async def test_molmo_grounder_normalizes_resized_coordinates() -> None:
    captured_path = ""
    captured_prompt = ""
    captured_content_type = ""
    captured_body_len = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal captured_path, captured_prompt, captured_content_type, captured_body_len
        captured_path = request.url.path
        captured_prompt = request.url.params.get("prompt", "")
        captured_content_type = request.headers.get("content-type", "")
        captured_body_len = len(request.content)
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

    assert captured_path == "/predict/binary"
    assert captured_prompt == "Point to the center button"
    assert captured_content_type == "image/jpeg"
    assert captured_body_len > 0
    assert res.source == "model"
    assert res.point.x == pytest.approx(0.5, abs=1e-3)
    assert res.point.y == pytest.approx(0.5, abs=1e-3)


async def test_molmo_grounder_falls_back_to_json_when_binary_unavailable() -> None:
    seen_paths: list[str] = []
    captured_payload: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal captured_payload
        seen_paths.append(request.url.path)
        if request.url.path == "/predict/binary":
            return httpx.Response(404, json={"detail": "Not Found"})
        captured_payload = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "generated_text": "<points>ok</points>",
                "points": [[1.0, 0.0, 200.0, 150.0]],
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        grounder = MolmoPointHttpGrounder("http://molmo.test", max_image_size=400, client=client)
        shot = Screenshot.from_pil(Image.new("RGB", (400, 300)))
        res1 = await grounder.locate(shot, "OK button")
        res2 = await grounder.locate(shot, "OK button")

    assert seen_paths == ["/predict/binary", "/predict", "/predict"]
    assert captured_payload["prompt"] == "Point to OK button"
    assert res1.point.x == pytest.approx(0.5, abs=1e-3)
    assert res2.point.y == pytest.approx(0.5, abs=1e-3)


def test_molmo_grounder_normalizes_http_localhost_to_ipv4() -> None:
    g_http = MolmoPointHttpGrounder("http://localhost:8000/")
    assert g_http._base_url == "http://127.0.0.1:8000"

    g_https = MolmoPointHttpGrounder("https://localhost:8443")
    assert g_https._base_url == "https://localhost:8443"


def test_screenshot_resize_jpeg_caches_per_params() -> None:
    shot = Screenshot.from_pil(Image.new("RGB", (1920, 1080), color=(40, 80, 120)))
    b1, sz1 = shot.resize_jpeg(max_size=1024, quality=90)
    b2, sz2 = shot.resize_jpeg(max_size=1024, quality=90)
    b3, sz3 = shot.resize_jpeg(max_size=640, quality=80)

    assert b1 is b2
    assert sz1 == sz2
    assert sz3.width == 640
    assert b3 != b1


async def test_local_molmo_grounder_lazy_load_locate_and_close() -> None:
    from unittest.mock import MagicMock

    from joe.core.config import JoeConfig
    from joe.grounders import LocalMolmoGrounder, create_grounder
    from joe.serving import MolmoPredictResponse, PointingBackend

    backend = MagicMock(spec=PointingBackend)
    backend.is_loaded = False
    backend.model_path = "allenai/MolmoPoint-GUI-8B"
    backend.device = "cuda:0"

    def _fake_load() -> None:
        backend.is_loaded = True

    def _fake_unload() -> None:
        backend.is_loaded = False

    backend.load.side_effect = _fake_load
    backend.unload.side_effect = _fake_unload
    backend.predict.return_value = MolmoPredictResponse(
        generated_text="<points>btn</points>",
        points=[
            [1.0, 0.0, 100.0, 100.0],
            [2.0, 0.0, 512.0, 288.0],
        ],
        image_size=(1024, 576),
        full_time_seconds=0.25,
        preprocess_time_seconds=0.01,
        infer_time_seconds=0.23,
        postprocess_time_seconds=0.01,
    )

    grounder = LocalMolmoGrounder(profile="turbo", max_image_size=1024, backend=backend)
    assert isinstance(grounder, Grounder)

    shot = Screenshot.from_pil(Image.new("RGB", (2560, 1440), color=(20, 20, 20)))
    res = await grounder.locate(shot, "center button", hint=NormalizedPoint(x=0.5, y=0.5))

    backend.load.assert_called_once()
    backend.predict.assert_called_once()
    assert res.source == "model"
    assert res.point.x == pytest.approx(0.5, abs=1e-3)
    assert res.point.y == pytest.approx(0.5, abs=1e-3)
    assert await grounder.health_check() is True

    await grounder.aclose()
    backend.unload.assert_called_once()

    created = create_grounder(
        JoeConfig(_env_file=None, grounder_kind="molmo_local", molmo_profile="turbo")
    )
    assert isinstance(created, LocalMolmoGrounder)


async def test_batch_follow_up_actions_ground_against_initial_frame(
    make_driver: object,
    make_vision: object,
) -> None:
    from typing import cast

    from joe.core.types import GroundingResult, PlannedAction, QueuedAction
    from joe.engine.agent import AsyncAgent
    from tests.unit.conftest import DriverFactory, VisionFactory, make_screenshot

    seen_shots: list[Screenshot] = []

    class RecordingGrounder:
        async def locate(
            self,
            screenshot: Screenshot,
            target: str,
            *,
            hint: NormalizedPoint | None = None,
        ) -> GroundingResult:
            _ = (target, hint)
            seen_shots.append(screenshot)
            return GroundingResult(point=NormalizedPoint(x=0.5, y=0.5), source="model")

    driver_factory = cast(DriverFactory, make_driver)
    vision_factory = cast(VisionFactory, make_vision)

    shot0 = make_screenshot((10, 10, 10))
    shot1 = make_screenshot((80, 80, 80))
    shot2 = make_screenshot((160, 160, 160))
    driver = driver_factory([shot0, shot1, shot2, shot2])
    vision = vision_factory(
        plans=[
            PlannedAction(
                action="click",
                reasoning="Click 5 then +",
                target_description="Button 5",
                expected_outcome="5 clicked",
                follow_up_actions=[
                    QueuedAction(
                        action="click",
                        target_description="Button +",
                        expected_outcome="+ clicked",
                    )
                ],
            ),
            PlannedAction(action="finish", reasoning="Done", final_answer="ok"),
        ]
    )
    agent = AsyncAgent(driver=driver, grounder=RecordingGrounder(), vision=vision)
    res = await agent.act("Click 5 and +")

    assert res.succeeded is True
    assert len(seen_shots) == 2
    assert seen_shots[0] is shot0
    assert seen_shots[1] is shot0


async def test_agent_act_runs_speculative_prefetch_and_batch_grounding(
    make_driver: object,
    make_vision: object,
) -> None:
    from collections.abc import Sequence
    from typing import cast

    from joe.core.types import GroundingResult, PlannedAction, QueuedAction
    from joe.engine.agent import AsyncAgent
    from tests.unit.conftest import DriverFactory, VisionFactory, make_screenshot

    prefetched: list[Screenshot] = []
    batch_calls: list[list[str]] = []
    single_calls: list[str] = []

    class PrefetchAndBatchGrounder:
        async def prefetch(self, screenshot: Screenshot) -> str | None:
            prefetched.append(screenshot)
            return "prefetched-hash"

        async def locate(
            self,
            screenshot: Screenshot,
            target: str,
            *,
            hint: NormalizedPoint | None = None,
        ) -> GroundingResult:
            _ = (screenshot, hint)
            single_calls.append(target)
            return GroundingResult(point=NormalizedPoint(x=0.5, y=0.5), source="model")

        async def locate_batch(
            self,
            screenshot: Screenshot,
            targets: Sequence[str],
            *,
            hints: Sequence[NormalizedPoint | None] | None = None,
        ) -> list[GroundingResult]:
            _ = (screenshot, hints)
            batch_calls.append(list(targets))
            return [
                GroundingResult(point=NormalizedPoint(x=0.2 + 0.1 * i, y=0.5), source="model")
                for i in range(len(targets))
            ]

    driver_factory = cast(DriverFactory, make_driver)
    vision_factory = cast(VisionFactory, make_vision)

    shot0 = make_screenshot((10, 10, 10))
    shot1 = make_screenshot((80, 80, 80))
    shot2 = make_screenshot((160, 160, 160))
    driver = driver_factory([shot0, shot1, shot2, shot2])
    vision = vision_factory(
        plans=[
            PlannedAction(
                action="click",
                reasoning="Click 5 then +",
                target_description="Button 5",
                expected_outcome="5 clicked",
                follow_up_actions=[
                    QueuedAction(
                        action="click",
                        target_description="Button +",
                        expected_outcome="+ clicked",
                    )
                ],
            ),
            PlannedAction(action="finish", reasoning="Done", final_answer="ok"),
        ]
    )
    agent = AsyncAgent(driver=driver, grounder=PrefetchAndBatchGrounder(), vision=vision)
    res = await agent.act("Click 5 and +")

    assert res.succeeded is True
    assert shot0 in prefetched
    assert batch_calls == [["Button 5", "Button +"]]
    assert single_calls == []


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

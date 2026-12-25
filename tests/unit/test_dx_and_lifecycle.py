"""Unit tests for Batch 1-3 optimizations: httpx pooling, async tracer, on_step, and Rich CLI DX."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image
from pydantic import BaseModel
from pytest_mock import MockerFixture

from iris.cli._format import (
    _error_hint,
    render_action_result,
    render_doctor,
    render_run_header,
    render_task_result,
    render_trace_list,
)
from iris.cli.app import _parse_extract_fields
from iris.core.config import IrisConfig
from iris.core.errors import DriverError, GroundingError
from iris.core.types import (
    ActionResult,
    NormalizedPoint,
    PlannedAction,
    StepRecord,
    TaskResult,
    TokenUsage,
    TraceEvent,
)
from iris.engine.agent import AsyncAgent
from iris.grounders import MolmoPointHttpGrounder, OpenAIVisionGrounder
from iris.trace import LocalArtifactTracer, load_trace_events, make_run_name
from tests.unit.conftest import DriverFactory, GrounderFactory, VisionFactory, make_screenshot


@pytest.mark.asyncio
async def test_grounders_reuse_persistent_httpx_client_and_aclose() -> None:
    molmo = MolmoPointHttpGrounder(base_url="http://localhost:8000")
    c1 = molmo._get_client()
    c2 = molmo._get_client()
    assert c1 is c2
    await molmo.aclose()
    assert molmo._owned_client is None

    openai = OpenAIVisionGrounder(base_url="http://localhost:8080/v1")
    o1 = openai._get_client()
    o2 = openai._get_client()
    assert o1 is o2
    await openai.aclose()
    assert openai._owned_client is None


@pytest.mark.asyncio
async def test_local_artifact_tracer_async_writes_and_max_image_size(tmp_path: Path) -> None:
    tracer = LocalArtifactTracer(
        tmp_path / "traces",
        max_image_size=160,
        async_writes=True,
    )
    shot = make_screenshot(size=(800, 600))
    await tracer.record(
        TraceEvent(step=1, kind="click", target="OK", point=NormalizedPoint(x=0.5, y=0.5)),
        screenshot=shot,
    )
    await tracer.flush()
    tracer.close()

    events = load_trace_events(tracer.run_dir)
    assert len(events) == 1
    saved_img = Image.open(tracer.run_dir / "step_0001_click.png")
    assert max(saved_img.size) == 160


@pytest.mark.asyncio
async def test_agent_act_invokes_on_step_callback(
    make_driver: DriverFactory,
    make_grounder: GrounderFactory,
    make_vision: VisionFactory,
) -> None:
    seen_steps: list[StepRecord] = []
    driver = make_driver([make_screenshot((200, 200, 200)), make_screenshot((20, 20, 20))])
    grounder = make_grounder(NormalizedPoint(x=0.5, y=0.5))
    vision = make_vision(
        plans=[
            PlannedAction(
                action="click",
                reasoning="Click OK",
                target_description="OK",
                expected_outcome="Dialog closes",
            ),
            PlannedAction(action="finish", reasoning="Done", final_answer="Finished"),
        ]
    )
    agent = AsyncAgent(driver=driver, grounder=grounder, vision=vision)
    res = await agent.act("Click OK", on_step=seen_steps.append)
    assert res.succeeded is True
    assert len(seen_steps) == 1
    assert seen_steps[0].result.kind == "click"


def test_rich_cli_renderers_and_error_hints(mocker: MockerFixture) -> None:
    # Exercise Rich TTY branch directly
    mocker.patch("iris.cli._format.should_use_json", return_value=False)

    render_doctor(
        {
            "driver": "windows",
            "capture_backend": "dxgi",
            "display": {"name": "primary", "width": 3840, "height": 2160, "scale_factor": 2.0},
            "grounder_kind": "molmo",
            "grounder_url": "http://localhost:8000",
            "grounder_reachable": True,
        }
    )
    render_action_result(
        ActionResult(
            kind="click",
            succeeded=True,
            target="Submit",
            point=NormalizedPoint(x=0.5, y=0.5),
            screen_changed=True,
            latency_ms=42.0,
        )
    )
    render_task_result(
        TaskResult(
            goal="Submit form",
            succeeded=True,
            summary="Done",
            total_latency_ms=1500.0,
            total_usage=TokenUsage(input_tokens=1000, output_tokens=120),
        )
    )
    render_trace_list(
        [
            {
                "run_dir": ".iris_traces/run_1",
                "summary": {
                    "succeeded_steps": 2,
                    "total_steps": 2,
                    "total_latency_ms": 4000.0,
                    "total_tokens": 2000,
                    "avg_drift_px": 5.2,
                },
            }
        ]
    )

    assert "--adb-port 5038" in (_error_hint(DriverError("Timed out running adb devices")) or "")
    assert "serve-molmo" in (_error_hint(GroundingError("MolmoPoint request failed")) or "")
    render_run_header(
        command="act",
        driver_label="WindowsDriver (dxgi)",
        vision_model="google:gemini-3.8-flash",
        thinking_budget=0,
        grounder_label="molmo",
    )


def test_default_thinking_budget_and_meaningful_run_name() -> None:
    assert IrisConfig().vision_thinking_budget == 0
    en_name = make_run_name("calculate 5 + 5 and get the answer")
    assert en_name.endswith("_calculate-5-5-and-get-the-answer")
    zh_name = make_run_name("打开设置并进入电池")
    assert zh_name.endswith("_打开设置并进入电池")
    assert make_run_name(None).startswith("run_")


@pytest.mark.asyncio
async def test_agent_act_with_output_schema_extracts_structured_result(
    make_driver: DriverFactory,
    make_grounder: GrounderFactory,
    make_vision: VisionFactory,
) -> None:
    class CalcAnswer(BaseModel):
        answer: int

    driver = make_driver([make_screenshot()])
    vision = make_vision(
        plans=[PlannedAction(action="finish", reasoning="done", final_answer="The answer is 10")]
    )
    vision.extract.return_value = CalcAnswer(answer=10)

    agent = AsyncAgent(driver=driver, grounder=make_grounder(), vision=vision)
    res = await agent.act("calculate 5 + 5", output_schema=CalcAnswer)
    assert res.succeeded is True
    assert isinstance(res.output, CalcAnswer)
    assert res.output.answer == 10


def test_parse_extract_fields_cross_shell_formats() -> None:
    assert _parse_extract_fields('{"answer":"int"}') == {"answer": "int"}
    # Windows PowerShell strips double quotes from '{"answer":"int"}' -> '{answer:int}'
    assert _parse_extract_fields("{answer:int}") == {"answer": "int"}
    assert _parse_extract_fields("answer:int") == {"answer": "int"}
    assert _parse_extract_fields("answer:int, tags:list[str], ok=bool") == {
        "answer": "int",
        "tags": "list[str]",
        "ok": "bool",
    }
    with pytest.raises(ValueError, match="name:type"):
        _parse_extract_fields("answer_only")
    with pytest.raises(ValueError):
        _parse_extract_fields("{}")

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
from iris.cli.install_agent import install_agent_integration
from iris.core.config import IrisConfig
from iris.core.errors import DriverError, GroundingError
from iris.core.types import (
    ActionResult,
    GroundingResult,
    NormalizedBox,
    NormalizedPoint,
    PlannedAction,
    QueuedAction,
    Screenshot,
    StepRecord,
    TaskResult,
    TokenUsage,
    TraceEvent,
)
from iris.engine.agent import AsyncAgent
from iris.engine.diff import compare_screenshots
from iris.engine.primitives import AsyncPrimitives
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


def test_grid_diff_catches_remote_small_change_on_4k() -> None:
    img_before = Image.new("RGB", (3840, 2160), (20, 20, 20))
    img_after = img_before.copy()
    # Draw a small ~120x60 digit update in the top-left Calculator display area (far from keypad)
    for x in range(180, 300):
        for y in range(300, 360):
            img_after.putpixel((x, y), (240, 240, 240))

    shot_before = Screenshot.from_pil(img_before)
    shot_after = Screenshot.from_pil(img_after)
    # Click happened far away on the keypad (y=0.44 -> y=950px, outside 360px ROI)
    diff = compare_screenshots(
        shot_before,
        shot_after,
        focus_point=NormalizedPoint(x=0.16, y=0.44),
    )
    assert diff.changed is True
    assert diff.changed_ratio < 0.001
    assert diff.max_tile_changed_ratio is not None
    assert diff.max_tile_changed_ratio >= 0.005

    same_diff = compare_screenshots(shot_before, shot_before)
    assert same_diff.changed is False


@pytest.mark.asyncio
async def test_box_aware_drift_guard_catches_sibling_button_miss(
    make_driver: DriverFactory,
    make_grounder: GrounderFactory,
) -> None:
    shot = make_screenshot()
    driver = make_driver([shot])
    # Reproduce Step 7: Backspace box at right column, Grounder drifted 0.0815 left onto CE
    box = NormalizedBox(x1=0.141, y1=0.228, x2=0.181, y2=0.264)
    grounder = make_grounder(point=NormalizedPoint(x=0.0795, y=0.2427))
    primitives = AsyncPrimitives(driver=driver, grounder=grounder)

    res = await primitives.click(
        "Backspace button",
        hint=box.center,
        hint_box=box,
        screenshot=shot,
    )
    assert res.grounding_source == "direct"
    assert res.point == box.center
    assert "drift_guard" in str(res.details.get("grounder_raw_text", ""))

    # Grounder inside the box should be trusted as "model"
    good_grounder = make_grounder(point=NormalizedPoint(x=0.162, y=0.245))
    primitives_ok = AsyncPrimitives(driver=driver, grounder=good_grounder)
    res_ok = await primitives_ok.click(
        "Backspace button",
        hint=box.center,
        hint_box=box,
        screenshot=shot,
    )
    assert res_ok.grounding_source == "model"
    assert res_ok.point == NormalizedPoint(x=0.162, y=0.245)


@pytest.mark.asyncio
async def test_multi_action_batch_and_extract_trace_accounting(
    tmp_path: Path,
    make_driver: DriverFactory,
    make_grounder: GrounderFactory,
    make_vision: VisionFactory,
) -> None:
    class CalcAnswer(BaseModel):
        answer: int

    shots = [make_screenshot(color=(i * 20, i * 20, i * 20)) for i in range(10)]
    driver = make_driver(shots)
    grounder = make_grounder()
    grounder.locate.side_effect = [
        GroundingResult(point=NormalizedPoint(x=0.1, y=0.4), source="model"),
        GroundingResult(point=NormalizedPoint(x=0.2, y=0.4), source="model"),
        GroundingResult(point=NormalizedPoint(x=0.1, y=0.4), source="model"),
        GroundingResult(point=NormalizedPoint(x=0.2, y=0.5), source="model"),
    ]
    vision = make_vision(
        plans=[
            PlannedAction(
                action="click",
                reasoning="Compute 5 + 5 in one batch",
                target_description="5",
                usage=TokenUsage(input_tokens=100, output_tokens=20),
                follow_up_actions=[
                    QueuedAction(action="click", target_description="+"),
                    QueuedAction(action="click", target_description="5"),
                    QueuedAction(action="click", target_description="="),
                ],
            ),
            PlannedAction(
                action="finish",
                reasoning="Display shows 10",
                final_answer="10",
                usage=TokenUsage(input_tokens=100, output_tokens=10),
            ),
        ]
    )
    vision.extract.return_value = CalcAnswer(answer=10)
    vision.last_usage = TokenUsage(input_tokens=50, output_tokens=15)

    tracer = LocalArtifactTracer(tmp_path / "traces", run_name="batch_run", async_writes=False)
    live_steps: list[StepRecord] = []
    agent = AsyncAgent(driver=driver, grounder=grounder, vision=vision, tracer=tracer)
    res = await agent.act(
        "calculate 5 + 5",
        output_schema=CalcAnswer,
        on_step=live_steps.append,
    )

    assert res.succeeded is True
    assert isinstance(res.output, CalcAnswer)
    assert res.output.answer == 10
    # 4 actions executed from only 2 planner calls (batch + finish)!
    assert len(res.steps) == 4
    assert len(live_steps) == 4
    assert vision.plan_step.await_count == 2
    assert res.total_usage.input_tokens == 250
    assert res.total_usage.output_tokens == 45

    events = load_trace_events(tracer.run_dir)
    assert [e.kind for e in events] == ["click", "click", "click", "click", "finish", "extract"]
    assert [e.step for e in events] == [1, 2, 3, 4, 5, 6]
    assert events[-1].goal == "calculate 5 + 5"
    assert events[-1].timings is not None


def test_install_agent_integration_merges_mcp_and_copies_skill(tmp_path: Path) -> None:
    import json

    fake_home = tmp_path / "home"
    mcp_cfg = fake_home / ".gemini" / "config" / "mcp_config.json"
    mcp_cfg.parent.mkdir(parents=True, exist_ok=True)
    mcp_cfg.write_text(
        json.dumps({"mcpServers": {"existing": {"command": "echo"}}}),
        encoding="utf-8",
    )

    # Dry-run should not write skill directory or alter mcp_config.json
    dry = install_agent_integration("antigravity", home_dir=fake_home, dry_run=True)
    assert dry["dry_run"] is True
    assert not (fake_home / ".gemini" / "config" / "skills" / "iris-gui").exists()

    res = install_agent_integration("antigravity", home_dir=fake_home)
    assert res["targets"]["antigravity"]["skill_status"] == "installed"
    assert res["targets"]["antigravity"]["mcp_status"] == "added"
    assert (fake_home / ".gemini" / "config" / "skills" / "iris-gui" / "SKILL.md").is_file()
    assert (
        fake_home / ".gemini" / "config" / "skills" / "iris-gui" / "references" / "setup.md"
    ).is_file()

    merged = json.loads(mcp_cfg.read_text(encoding="utf-8"))
    assert "existing" in merged["mcpServers"]
    assert merged["mcpServers"]["iris"]["command"] == "uv"
    assert "mcp" in merged["mcpServers"]["iris"]["args"]


def test_install_agent_wheel_fallback_uses_bundled_skill_and_iris_command(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    from iris.cli import install_agent as mod

    bundled_dir = tmp_path / "bundled_skill"
    bundled_dir.mkdir()
    (bundled_dir / "SKILL.md").write_text("# Iris Skill\n", encoding="utf-8")

    def _no_repo(_start: Path | None = None) -> Path:
        raise FileNotFoundError("no repo")

    monkeypatch.setattr(mod, "find_repo_root", _no_repo)
    monkeypatch.setattr(mod, "_locate_bundled_skill_dir", lambda _stack: bundled_dir)

    fake_home = tmp_path / "home"
    res = install_agent_integration("antigravity", home_dir=fake_home)
    assert res["repo_dir"] is None
    assert (fake_home / ".gemini" / "config" / "skills" / "iris-gui" / "SKILL.md").is_file()

    mcp_cfg = fake_home / ".gemini" / "config" / "mcp_config.json"
    merged = json.loads(mcp_cfg.read_text(encoding="utf-8"))
    assert merged["mcpServers"]["iris"] == {
        "command": "iris",
        "args": ["mcp", "--transport", "stdio"],
    }


@pytest.mark.asyncio
async def test_type_text_clear_and_press_enter(make_driver: DriverFactory) -> None:
    driver = make_driver([make_screenshot()])
    primitives = AsyncPrimitives(driver=driver)

    res = await primitives.type_text("12*8", clear=True, press_enter=True)
    assert res.succeeded is True
    assert res.details.get("clear") is True
    assert res.details.get("press_enter") is True
    press_calls = [call.args[0] for call in driver.press.await_args_list]
    assert press_calls == [["ctrl", "a"], ["backspace"], ["enter"]]
    driver.type_text.assert_awaited_once_with("12*8", paste=False, interval_s=0.0)


@pytest.mark.asyncio
async def test_zoom_drift_guard_retry_refines_inside_box(
    make_driver: DriverFactory,
    make_grounder: GrounderFactory,
) -> None:
    shot = make_screenshot(size=(1920, 1080))
    driver = make_driver([shot])
    box = NormalizedBox(x1=0.141, y1=0.228, x2=0.181, y2=0.264)
    # 1st call (full frame) misses left onto CE; 2nd call (zoomed crop) hits center (0.5, 0.5)
    grounder = make_grounder()
    grounder.locate.side_effect = [
        GroundingResult(point=NormalizedPoint(x=0.0795, y=0.2427), source="model"),
        GroundingResult(point=NormalizedPoint(x=0.5, y=0.5), source="model"),
    ]
    primitives = AsyncPrimitives(driver=driver, grounder=grounder)

    res = await primitives.click(
        "Backspace button",
        hint=box.center,
        hint_box=box,
        screenshot=shot,
    )
    assert grounder.locate.await_count == 2
    assert res.grounding_source == "model"
    assert "zoom_drift_retry" in str(res.details.get("grounder_raw_text", ""))
    assert res.point is not None
    assert box.x1 <= res.point.x <= box.x2
    assert box.y1 <= res.point.y <= box.y2

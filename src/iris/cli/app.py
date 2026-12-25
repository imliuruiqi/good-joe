"""Typer CLI exposing Iris primitives and autonomous act() for humans and AI agents."""

from __future__ import annotations

import json
import os
import webbrowser
from pathlib import Path
from typing import Annotated, Any

import typer
from dotenv import load_dotenv

os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

from iris.cli._format import (
    cli_guard,
    emit_json,
    live_status,
    log_live_step,
    render_action_result,
    render_doctor,
    render_kv_result,
    render_run_header,
    render_task_result,
)
from iris.cli.install_agent import AgentTarget, install_agent_integration
from iris.cli.trace import trace_app
from iris.core.config import DriverKind, GrounderKind, IrisConfig, OpenAIGrounderPreset
from iris.core.errors import IrisError, VisionError
from iris.core.geometry import normalized_to_display_pixel
from iris.drivers import create_driver, list_adb_devices
from iris.engine.sync import Agent, Iris, run_sync
from iris.grounders import create_grounder
from iris.mcp_server import McpTransport, build_dynamic_extract_schema, run_mcp_server
from iris.serving.molmo import (
    MOLMO_PROFILES,
    MolmoProfile,
    QuantBackend,
    export_quantized_molmo,
    resolve_molmo_profile,
    run_molmo_server,
)
from iris.trace import LocalArtifactTracer, make_run_name

app = typer.Typer(
    name="iris",
    help="Pure-vision, AI-native, local-first GUI automation CLI.",
    no_args_is_help=True,
)
app.add_typer(trace_app, name="trace")

MolmoUrlOpt = Annotated[
    str | None,
    typer.Option("--molmo-url", help="MolmoPoint HTTP URL (default: IRIS_MOLMO_URL)."),
]
GrounderKindOpt = Annotated[
    GrounderKind | None,
    typer.Option("--grounder-kind", help="Grounder backend: molmo | openai (IRIS_GROUNDER_KIND)."),
]
GrounderUrlOpt = Annotated[
    str | None,
    typer.Option("--grounder-url", help="Override Grounder base URL (Molmo or OpenAI-compatible)."),
]
GrounderModelOpt = Annotated[
    str | None,
    typer.Option("--grounder-model", help="OpenAI-compatible grounder model name."),
]
GrounderPresetOpt = Annotated[
    OpenAIGrounderPreset | None,
    typer.Option(
        "--grounder-preset",
        help="OpenAI grounder preset: holo15 | holo2 | ui_venus | qwen_vl.",
    ),
]
DriverOpt = Annotated[
    DriverKind | None,
    typer.Option("--driver", help="Target driver: auto | windows | android (IRIS_DRIVER_KIND)."),
]
AdbSerialOpt = Annotated[
    str | None,
    typer.Option("--adb-serial", help="Android device serial for --driver android."),
]
AdbPortOpt = Annotated[
    int | None,
    typer.Option("--adb-port", help="Custom ADB server port (e.g. 5038 if 5037 is occupied)."),
]
DryRunOpt = Annotated[
    bool,
    typer.Option("--dry-run", help="Simulate actions (Plan + Ground + Trace) without injecting."),
]
VisionOpt = Annotated[
    str | None,
    typer.Option("--vision", help="pydantic-ai model string (default: IRIS_VISION_MODEL)."),
]
CacheDirOpt = Annotated[
    Path | None,
    typer.Option("--cache-dir", help="Visual template cache dir (default: IRIS_CACHE_DIR)."),
]
TraceDirOpt = Annotated[
    Path | None,
    typer.Option("--trace-dir", help="Visual trace output dir (default: IRIS_TRACE_DIR)."),
]
JsonOpt = Annotated[
    bool,
    typer.Option("--json", help="Emit strict machine-readable JSON (auto-enabled on pipes)."),
]


_cli_guard = cli_guard
_echo_json = emit_json


def _load_config() -> IrisConfig:
    load_dotenv(Path.cwd() / ".env")
    return IrisConfig()


def _resolve_session_kwargs(
    *,
    molmo_url: str | None = None,
    grounder_kind: GrounderKind | None = None,
    grounder_url: str | None = None,
    grounder_model: str | None = None,
    grounder_preset: OpenAIGrounderPreset | None = None,
    driver_kind: DriverKind | None = None,
    adb_serial: str | None = None,
    adb_port: int | None = None,
    dry_run: bool = False,
    vision: str | None = None,
    cache_dir: Path | None = None,
    trace_dir: Path | None = None,
    use_grounder: bool = False,
    require_vision: bool = False,
) -> dict[str, Any]:
    cfg = _load_config()
    updates: dict[str, Any] = {}
    if driver_kind is not None:
        updates["driver_kind"] = driver_kind
    if adb_serial is not None:
        updates["adb_serial"] = adb_serial
    if adb_port is not None:
        updates["adb_server_port"] = adb_port
    if grounder_kind is not None:
        updates["grounder_kind"] = grounder_kind
    if dry_run:
        updates["dry_run"] = True
    if updates:
        cfg = cfg.model_copy(update=updates)

    resolved_vision = vision if vision is not None else cfg.vision_model
    if require_vision and not resolved_vision:
        raise VisionError("Vision model required: pass --vision or set IRIS_VISION_MODEL.")

    resolved_url = grounder_url or molmo_url
    resolved_grounder = (
        create_grounder(
            cfg,
            kind=grounder_kind,
            base_url=resolved_url,
            model=grounder_model,
            preset=grounder_preset,
        )
        if use_grounder
        else None
    )
    return {
        "grounder": resolved_grounder,
        "vision": resolved_vision if require_vision else None,
        "cache": (cache_dir if cache_dir is not None else cfg.cache_dir) if use_grounder else None,
        "tracer": trace_dir if trace_dir is not None else cfg.trace_dir,
        "config": cfg,
    }


@app.command()
def doctor(
    molmo_url: MolmoUrlOpt = None,
    grounder_kind: GrounderKindOpt = None,
    grounder_url: GrounderUrlOpt = None,
    driver: DriverOpt = None,
    adb_serial: AdbSerialOpt = None,
    json_output: JsonOpt = False,
) -> None:
    """Check target driver display geometry (Windows/Android) and Grounder server connectivity."""
    with _cli_guard(json_output=json_output):
        cfg = _load_config()
        resolved_driver_kind = driver or cfg.driver_kind
        resolved_serial = adb_serial if adb_serial is not None else cfg.adb_serial
        resolved_kind = grounder_kind or cfg.grounder_kind
        resolved_url = (
            grounder_url
            or molmo_url
            or (cfg.openai_grounder_url if resolved_kind == "openai" else cfg.molmo_url)
        )

        with live_status(
            f"Checking {resolved_driver_kind} driver & {resolved_kind} grounder...",
            json_output=json_output,
        ):
            drv = create_driver(
                resolved_driver_kind,
                config=cfg.driver,
                adb_serial=resolved_serial,
                adb_path=cfg.adb_path,
                adb_server_port=cfg.adb_server_port,
            )
            display = drv.display_info()
            grounder = create_grounder(cfg, kind=resolved_kind, base_url=resolved_url)
            reachable = run_sync(grounder.health_check())
        payload: dict[str, Any] = {
            "driver": resolved_driver_kind,
            **(
                {"capture_backend": getattr(drv, "capture_backend", None)}
                if hasattr(drv, "capture_backend")
                else {}
            ),
            "display": display.model_dump(),
            "grounder_kind": resolved_kind,
            "grounder_url": resolved_url,
            "grounder_reachable": reachable,
            "molmo_url": resolved_url if resolved_kind == "molmo" else cfg.molmo_url,
            "molmo_reachable": reachable if resolved_kind == "molmo" else None,
        }
        if resolved_driver_kind == "android":
            payload["adb_devices"] = [
                d.model_dump()
                for d in list_adb_devices(
                    adb_path=cfg.adb_path,
                    server_port=cfg.adb_server_port,
                )
            ]
        render_doctor(payload, json_output=json_output)


@app.command()
def screenshot(
    out: Annotated[Path, typer.Option("--out", "-o", help="Output PNG path.")] = Path("screen.png"),
    driver: DriverOpt = None,
    adb_serial: AdbSerialOpt = None,
    adb_port: AdbPortOpt = None,
    json_output: JsonOpt = False,
) -> None:
    """Capture the active display screenshot to a PNG file."""
    with _cli_guard(json_output=json_output):
        with (
            Iris(
                **_resolve_session_kwargs(
                    driver_kind=driver, adb_serial=adb_serial, adb_port=adb_port
                )
            ) as client,
            live_status("Capturing screenshot...", json_output=json_output),
        ):
            shot = client.screenshot()
        out.parent.mkdir(parents=True, exist_ok=True)
        shot.to_pil().save(out, format="PNG", compress_level=1)
        payload = {"saved": str(out), "width": shot.width, "height": shot.height}
        render_kv_result(
            payload,
            summary_line=(
                f"[bold green]OK[/bold green] Saved [cyan]{out}[/cyan] "
                f"[dim]({shot.width}×{shot.height})[/dim]"
            ),
            json_output=json_output,
        )


@app.command()
def ground(
    target: Annotated[str, typer.Argument(help="Natural-language UI element description.")],
    molmo_url: MolmoUrlOpt = None,
    grounder_kind: GrounderKindOpt = None,
    grounder_url: GrounderUrlOpt = None,
    grounder_model: GrounderModelOpt = None,
    grounder_preset: GrounderPresetOpt = None,
    driver: DriverOpt = None,
    adb_serial: AdbSerialOpt = None,
    cache_dir: CacheDirOpt = None,
    trace_dir: TraceDirOpt = None,
    json_output: JsonOpt = False,
) -> None:
    """Locate a UI target and emit coordinates without clicking."""
    with _cli_guard(json_output=json_output):
        with (
            Iris(
                **_resolve_session_kwargs(
                    molmo_url=molmo_url,
                    grounder_kind=grounder_kind,
                    grounder_url=grounder_url,
                    grounder_model=grounder_model,
                    grounder_preset=grounder_preset,
                    driver_kind=driver,
                    adb_serial=adb_serial,
                    cache_dir=cache_dir,
                    trace_dir=trace_dir,
                    use_grounder=True,
                )
            ) as client,
            live_status(f"Grounding {target!r}...", json_output=json_output),
        ):
            shot = client.screenshot()
            res = client.ground(target, screenshot=shot)
        px = normalized_to_display_pixel(res.point, shot.display)
        payload = {
            "target": target,
            "normalized": res.point.model_dump(),
            "pixel": px.model_dump(),
            "source": res.source,
            "confidence": res.confidence,
            "latency_ms": round(res.latency_ms, 2),
        }
        render_kv_result(
            payload,
            summary_line=(
                f"[bold green]OK[/bold green] [cyan]{target!r}[/cyan] -> "
                f"norm=({res.point.x:.3f}, {res.point.y:.3f})  "
                f"px=({px.x}, {px.y})  [dim]{res.source}, {res.latency_ms:.0f}ms[/dim]"
            ),
            json_output=json_output,
        )


@app.command()
def click(
    target: Annotated[str, typer.Argument(help="Natural-language UI element description.")],
    double: Annotated[bool, typer.Option("--double", help="Perform a double click.")] = False,
    right: Annotated[bool, typer.Option("--right", help="Perform a right click.")] = False,
    verify_change: Annotated[
        bool,
        typer.Option("--verify-change", help="Check pixel diff after clicking."),
    ] = False,
    dry_run: DryRunOpt = False,
    molmo_url: MolmoUrlOpt = None,
    grounder_kind: GrounderKindOpt = None,
    grounder_url: GrounderUrlOpt = None,
    driver: DriverOpt = None,
    adb_serial: AdbSerialOpt = None,
    adb_port: AdbPortOpt = None,
    cache_dir: CacheDirOpt = None,
    trace_dir: TraceDirOpt = None,
    json_output: JsonOpt = False,
) -> None:
    """Locate and click a UI target described in natural language."""
    with _cli_guard(json_output=json_output):
        with Iris(
            **_resolve_session_kwargs(
                molmo_url=molmo_url,
                grounder_kind=grounder_kind,
                grounder_url=grounder_url,
                driver_kind=driver,
                adb_serial=adb_serial,
                adb_port=adb_port,
                dry_run=dry_run,
                cache_dir=cache_dir,
                trace_dir=trace_dir,
                use_grounder=True,
            )
        ) as client:
            action = (
                client.right_click if right else client.double_click if double else client.click
            )
            with live_status(f"Locating & clicking {target!r}...", json_output=json_output):
                res = action(target, verify_change=verify_change)
        render_action_result(res, json_output=json_output)


@app.command("type")
def type_cmd(
    text: Annotated[str, typer.Argument(help="Unicode text to type.")],
    target: Annotated[
        str | None,
        typer.Option("--target", "-t", help="Optional element to click before typing."),
    ] = None,
    paste: Annotated[
        bool,
        typer.Option("--paste", help="Use clipboard/ADBKeyboard paste mode."),
    ] = False,
    clear: Annotated[
        bool,
        typer.Option("--clear", help="Select all and clear existing text before typing."),
    ] = False,
    press_enter: Annotated[
        bool,
        typer.Option("--enter", "--submit", help="Press Enter immediately after typing."),
    ] = False,
    dry_run: DryRunOpt = False,
    molmo_url: MolmoUrlOpt = None,
    grounder_kind: GrounderKindOpt = None,
    grounder_url: GrounderUrlOpt = None,
    driver: DriverOpt = None,
    adb_serial: AdbSerialOpt = None,
    adb_port: AdbPortOpt = None,
    cache_dir: CacheDirOpt = None,
    json_output: JsonOpt = False,
) -> None:
    """Type Unicode text into the focused control (or click --target first)."""
    with _cli_guard(json_output=json_output or True):
        client = Iris(
            **_resolve_session_kwargs(
                molmo_url=molmo_url,
                grounder_kind=grounder_kind,
                grounder_url=grounder_url,
                driver_kind=driver,
                adb_serial=adb_serial,
                adb_port=adb_port,
                dry_run=dry_run,
                cache_dir=cache_dir,
                use_grounder=target is not None,
            )
        )
        typer.echo(
            client.type_text(
                text, target=target, paste=paste, clear=clear, press_enter=press_enter
            ).model_dump_json()
        )


@app.command()
def press(
    keys: Annotated[str, typer.Argument(help="Key or chord, e.g. 'enter', 'ctrl+s', or 'back'.")],
    dry_run: DryRunOpt = False,
    driver: DriverOpt = None,
    adb_serial: AdbSerialOpt = None,
    adb_port: AdbPortOpt = None,
    json_output: JsonOpt = False,
) -> None:
    """Press a key or key chord."""
    with _cli_guard(json_output=json_output or True):
        client = Iris(
            **_resolve_session_kwargs(
                driver_kind=driver, adb_serial=adb_serial, adb_port=adb_port, dry_run=dry_run
            )
        )
        typer.echo(client.press(keys).model_dump_json())


@app.command()
def scroll(
    delta_y: Annotated[int, typer.Argument(help="Vertical scroll notches (+up / -down).")],
    target: Annotated[
        str | None,
        typer.Option("--target", "-t", help="Optional element to hover before scrolling."),
    ] = None,
    delta_x: Annotated[int, typer.Option("--delta-x", help="Horizontal scroll notches.")] = 0,
    dry_run: DryRunOpt = False,
    molmo_url: MolmoUrlOpt = None,
    grounder_kind: GrounderKindOpt = None,
    grounder_url: GrounderUrlOpt = None,
    driver: DriverOpt = None,
    adb_serial: AdbSerialOpt = None,
    adb_port: AdbPortOpt = None,
    json_output: JsonOpt = False,
) -> None:
    """Scroll vertically or horizontally."""
    with _cli_guard(json_output=json_output or True):
        client = Iris(
            **_resolve_session_kwargs(
                molmo_url=molmo_url,
                grounder_kind=grounder_kind,
                grounder_url=grounder_url,
                driver_kind=driver,
                adb_serial=adb_serial,
                adb_port=adb_port,
                dry_run=dry_run,
                use_grounder=target is not None,
            )
        )
        typer.echo(client.scroll(delta_y, target=target, delta_x=delta_x).model_dump_json())


@app.command()
def see(
    condition: Annotated[str, typer.Argument(help="Visual condition.")],
    vision: VisionOpt = None,
    driver: DriverOpt = None,
    adb_serial: AdbSerialOpt = None,
    adb_port: AdbPortOpt = None,
    json_output: JsonOpt = False,
) -> None:
    """Check whether a visual condition holds on screen (exit 0 if true, 1 if false)."""
    with _cli_guard(exit_code=2, json_output=json_output or True):
        client = Iris(
            **_resolve_session_kwargs(
                vision=vision,
                driver_kind=driver,
                adb_serial=adb_serial,
                adb_port=adb_port,
                require_vision=True,
            )
        )
        satisfied = client.see(condition)
        _echo_json({"condition": condition, "satisfied": satisfied})
        if not satisfied:
            raise typer.Exit(code=1)


@app.command()
def expect(
    condition: Annotated[str, typer.Argument(help="Visual condition that must be true.")],
    vision: VisionOpt = None,
    driver: DriverOpt = None,
    adb_serial: AdbSerialOpt = None,
    adb_port: AdbPortOpt = None,
    json_output: JsonOpt = False,
) -> None:
    """Assert that a visual condition is currently true."""
    with _cli_guard(json_output=json_output or True):
        Iris(
            **_resolve_session_kwargs(
                vision=vision,
                driver_kind=driver,
                adb_serial=adb_serial,
                adb_port=adb_port,
                require_vision=True,
            )
        ).expect(condition)
        _echo_json({"condition": condition, "passed": True})


@app.command("wait-for")
def wait_for(
    condition: Annotated[str, typer.Argument(help="Visual condition to wait for.")],
    vision: VisionOpt = None,
    driver: DriverOpt = None,
    adb_serial: AdbSerialOpt = None,
    adb_port: AdbPortOpt = None,
    timeout: Annotated[float, typer.Option("--timeout", help="Timeout in seconds.")] = 10.0,
    interval: Annotated[float, typer.Option("--interval", help="Poll interval seconds.")] = 0.5,
    json_output: JsonOpt = False,
) -> None:
    """Poll until a visual condition becomes true or time out."""
    with _cli_guard(json_output=json_output or True):
        client = Iris(
            **_resolve_session_kwargs(
                vision=vision,
                driver_kind=driver,
                adb_serial=adb_serial,
                adb_port=adb_port,
                require_vision=True,
            )
        )
        client.wait_for(condition, timeout_s=timeout, poll_interval_s=interval)
        _echo_json({"condition": condition, "passed": True})


def _parse_extract_fields(raw: str) -> dict[str, str]:
    """Parse ``--extract-fields`` from JSON or shell-friendly ``key:type,...`` syntax.

    Windows PowerShell strips unescaped double quotes from single-quoted args passed
    to native executables (turning ``'{"answer":"int"}'`` into ``{answer:int}``), so
    accepting both JSON and bare/braced ``key:type`` pairs keeps the CLI ergonomic
    across PowerShell, cmd, bash, and zsh.
    """
    text = raw.strip()
    if not text:
        raise ValueError("expected 'key:type,...' (e.g. answer:int) or a JSON object")

    try:
        loaded = json.loads(text)
    except json.JSONDecodeError:
        loaded = None
    else:
        if not isinstance(loaded, dict) or not loaded:
            raise ValueError("JSON value must be a non-empty object like {\"answer\":\"int\"}")
        return {str(k).strip(): str(v).strip() for k, v in loaded.items()}

    if text.startswith("{") and text.endswith("}"):
        text = text[1:-1].strip()
    if not text:
        raise ValueError("expected 'key:type,...' (e.g. answer:int)")

    # Split on top-level commas (ignore commas inside [...] such as dict[str, int]).
    parts: list[str] = []
    depth = 0
    start = 0
    for idx, ch in enumerate(text):
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            parts.append(text[start:idx])
            start = idx + 1
    parts.append(text[start:])

    fields: dict[str, str] = {}
    for item in parts:
        piece = item.strip()
        if not piece:
            continue
        sep = ":" if ":" in piece else "=" if "=" in piece else None
        if sep is None:
            raise ValueError(
                f"invalid field spec {piece!r}; use 'name:type' (e.g. answer:int,tags:list[str])"
            )
        raw_key, raw_type = piece.split(sep, 1)
        key = raw_key.strip().strip("\"'")
        type_spec = raw_type.strip().strip("\"'")
        if not key or not type_spec:
            raise ValueError(f"invalid field spec {piece!r}; both name and type are required")
        fields[key] = type_spec

    if not fields:
        raise ValueError("expected 'key:type,...' (e.g. answer:int)")
    return fields


@app.command()
def act(
    goal: Annotated[str, typer.Argument(help="High-level natural-language task to execute.")],
    vision: VisionOpt = None,
    molmo_url: MolmoUrlOpt = None,
    grounder_kind: GrounderKindOpt = None,
    grounder_url: GrounderUrlOpt = None,
    grounder_model: GrounderModelOpt = None,
    grounder_preset: GrounderPresetOpt = None,
    driver: DriverOpt = None,
    adb_serial: AdbSerialOpt = None,
    adb_port: AdbPortOpt = None,
    use_grounder: Annotated[
        bool,
        typer.Option(
            "--grounder/--no-grounder",
            help="Use dedicated Grounder (default) or single-model Planner direct coords.",
        ),
    ] = True,
    max_steps: Annotated[int, typer.Option("--max-steps", help="Maximum autonomous steps.")] = 15,
    thinking_budget: Annotated[
        int | None,
        typer.Option(
            "--thinking-budget",
            help="Override Vision Planner thinking token budget (default: 0).",
        ),
    ] = None,
    expect: Annotated[
        str | None,
        typer.Option("--expect", help="Post-act visual condition that must be true after finish."),
    ] = None,
    extract_fields: Annotated[
        str | None,
        typer.Option(
            "--extract-fields",
            help=(
                "Optional structured fields to extract on finish, e.g. "
                "'answer:int' or 'answer:int,items:list[str]' (also accepts JSON)."
            ),
        ),
    ] = None,
    run_name: Annotated[
        str | None,
        typer.Option("--run-name", help="Custom trace run folder name (default: timestamp+goal)."),
    ] = None,
    open_trace: Annotated[
        bool,
        typer.Option("--open-trace", help="Open the HTML trace report in browser when finished."),
    ] = False,
    dry_run: DryRunOpt = False,
    cache_dir: CacheDirOpt = None,
    experience_dir: Annotated[
        Path | None,
        typer.Option(
            "--experience-dir",
            help="Semantic experience memory dir (default: IRIS_EXPERIENCE_DIR).",
        ),
    ] = None,
    trace_dir: TraceDirOpt = None,
    json_output: JsonOpt = False,
) -> None:
    """Autonomously execute a multi-step GUI goal using Dual-Model or Single-Model mode."""
    with _cli_guard(exit_code=2, json_output=json_output):
        output_schema = None
        if extract_fields is not None:
            try:
                parsed_fields = _parse_extract_fields(extract_fields)
                output_schema = build_dynamic_extract_schema(parsed_fields)
            except Exception as exc:
                raise IrisError(f"Invalid --extract-fields: {exc}") from exc

        kwargs = _resolve_session_kwargs(
            molmo_url=molmo_url,
            grounder_kind=grounder_kind,
            grounder_url=grounder_url,
            grounder_model=grounder_model,
            grounder_preset=grounder_preset,
            driver_kind=driver,
            adb_serial=adb_serial,
            adb_port=adb_port,
            dry_run=dry_run,
            vision=vision,
            cache_dir=cache_dir,
            trace_dir=trace_dir,
            use_grounder=use_grounder,
            require_vision=True,
        )
        cfg: IrisConfig = kwargs["config"]
        if thinking_budget is not None:
            cfg = cfg.model_copy(update={"vision_thinking_budget": thinking_budget})
            kwargs["config"] = cfg
        if experience_dir is not None:
            kwargs["experience"] = experience_dir
        if kwargs.get("tracer") is not None:
            kwargs["trace_run_name"] = run_name or make_run_name(goal)

        with Agent(**kwargs) as agent:
            drv = agent.async_agent.primitives.driver
            cap = getattr(drv, "capture_backend", None)
            drv_label = f"{type(drv).__name__} ({cap})" if cap else type(drv).__name__
            render_run_header(
                command="act",
                driver_label=drv_label,
                vision_model=str(kwargs["vision"]),
                thinking_budget=cfg.vision_thinking_budget,
                grounder_label=(cfg.grounder_kind if use_grounder else "single-model"),
                dry_run=dry_run,
                json_output=json_output,
            )
            with live_status(f"Running goal: {goal!r}...", json_output=json_output):
                result = agent.act(
                    goal,
                    max_steps=max_steps,
                    dry_run=dry_run,
                    expect=expect,
                    output_schema=output_schema,
                    on_step=lambda rec: log_live_step(rec, json_output=json_output),
                )
            tracer = agent.async_agent.primitives.tracer
            resolved_run_dir = tracer.run_dir if isinstance(tracer, LocalArtifactTracer) else None

        render_task_result(result, trace_run_dir=resolved_run_dir, json_output=json_output)
        if open_trace and resolved_run_dir is not None:
            report_file = resolved_run_dir / "report.html"
            if report_file.exists():
                webbrowser.open(report_file.resolve().as_uri())
        if not result.succeeded:
            raise typer.Exit(code=1)


@app.command("serve-molmo")
def serve_molmo(
    model_path: Annotated[
        str | None,
        typer.Option(
            "--model-path",
            "-m",
            help="Local directory or HF repo ID (default: IRIS_MOLMO_MODEL_PATH).",
        ),
    ] = None,
    profile: Annotated[
        str | None,
        typer.Option(
            "--profile",
            "-P",
            help=(
                "Preset profile (default: IRIS_MOLMO_PROFILE or 'turbo'): "
                "'balanced' (~7.3GB VRAM, ~506ms), "
                "'fast' (16GB+ GPU, ~435ms), "
                "'turbo' (16GB+ GPU, ~435ms cold / ~244ms warm), "
                "or 'fp8' (Linux/WSL2, 6.7px precision)."
            ),
        ),
    ] = None,
    host: Annotated[str, typer.Option("--host", help="Bind host address.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", "-p", help="Bind TCP port.")] = 8000,
    load_in_4bit: Annotated[
        bool | None,
        typer.Option(
            "--4bit/--no-4bit",
            help="Override profile quantization (4-bit NF4 vs full precision).",
            rich_help_panel="Advanced Overrides",
        ),
    ] = None,
    cpu_offload: Annotated[
        bool | None,
        typer.Option(
            "--cpu-offload/--no-cpu-offload",
            help="Override FP32 CPU offload when VRAM is tight (<8GB GPU).",
            rich_help_panel="Advanced Overrides",
        ),
    ] = None,
    max_crops: Annotated[
        int | None,
        typer.Option(
            "--max-crops",
            help="Override max 378x378 ViT image crops (default: 6).",
            rich_help_panel="Advanced Overrides",
        ),
    ] = None,
    early_stop: Annotated[
        bool | None,
        typer.Option(
            "--early-stop/--no-early-stop",
            help="Override early stopping at `no_more_points` token.",
            rich_help_panel="Advanced Overrides",
        ),
    ] = None,
    dual_path_int4: Annotated[
        bool | None,
        typer.Option(
            "--dual-path-int4/--no-dual-path-int4",
            help="Override DualPath CUDA TinyGEMM INT4 decode.",
            rich_help_panel="Advanced Overrides",
        ),
    ] = None,
    kv_prefix_cache: Annotated[
        bool | None,
        typer.Option(
            "--kv-prefix-cache/--no-kv-prefix-cache",
            help="Override O(1) same-screenshot KV-prefix cache.",
            rich_help_panel="Advanced Overrides",
        ),
    ] = None,
    quant_backend: Annotated[
        str | None,
        typer.Option(
            "--quant-backend",
            help="Override backend: 'bnb4', 'torchao-fp8' (Linux), or 'none'.",
            rich_help_panel="Advanced Overrides",
        ),
    ] = None,
    compile_model: Annotated[
        bool | None,
        typer.Option(
            "--compile/--no-compile",
            help="Override PyTorch Inductor/Triton compile (Linux/WSL2 only).",
            rich_help_panel="Advanced Overrides",
        ),
    ] = None,
) -> None:
    """Start the native local MolmoPoint-GUI-8B HTTP grounding server (Windows & Linux)."""
    with _cli_guard():
        cfg = _load_config()
        raw_profile = profile if profile is not None else cfg.molmo_profile
        if raw_profile not in MOLMO_PROFILES:
            valid = ", ".join(MOLMO_PROFILES)
            raise typer.BadParameter(f"Must be one of: {valid}", param_hint="--profile")
        resolved_profile: MolmoProfile = raw_profile

        resolved_qb: QuantBackend | None = None
        if quant_backend is not None:
            if quant_backend not in ("bnb4", "torchao-fp8", "none"):
                raise typer.BadParameter(
                    "Must be one of: bnb4, torchao-fp8, none", param_hint="--quant-backend"
                )
            resolved_qb = quant_backend  # type: ignore[assignment]

        settings = resolve_molmo_profile(
            resolved_profile,
            load_in_4bit=load_in_4bit,
            cpu_offload=cpu_offload,
            max_crops=max_crops,
            early_stop=early_stop,
            dual_path_int4=dual_path_int4,
            kv_prefix_cache=kv_prefix_cache,
            quant_backend=resolved_qb,
            compile_model=compile_model,
        )
        resolved_model = model_path or cfg.molmo_model_path
        run_molmo_server(
            model_path=resolved_model,
            host=host,
            port=port,
            load_in_4bit=settings.quant_backend == "bnb4",
            cpu_offload=settings.cpu_offload,
            max_crops=settings.max_crops,
            early_stop=settings.early_stop,
            dual_path_int4=settings.dual_path_int4,
            kv_prefix_cache=settings.kv_prefix_cache,
            quant_backend=settings.quant_backend,
            compile_model=settings.compile_model,
        )


@app.command("quantize-molmo")
def quantize_molmo(
    output_dir: Annotated[
        Path,
        typer.Option("--out", "-o", help="Output dir for the ~6.6 GB pre-quantized checkpoint."),
    ],
    model_path: Annotated[
        str | None,
        typer.Option(
            "--model-path",
            "-m",
            help="Source MolmoPoint directory or HF repo ID (default: IRIS_MOLMO_MODEL_PATH).",
        ),
    ] = None,
) -> None:
    """Export an offline pre-quantized 4-bit NF4 + BF16 checkpoint (~6.6 GB, ~6s load)."""
    with _cli_guard():
        cfg = _load_config()
        resolved_model = model_path or cfg.molmo_model_path
        saved = export_quantized_molmo(resolved_model, output_dir)
        _echo_json({"saved": str(saved), "source": resolved_model})


@app.command("mcp")
def mcp_cmd(
    transport: Annotated[
        McpTransport,
        typer.Option("--transport", help="MCP transport: stdio | streamable-http | sse."),
    ] = "stdio",
    host: Annotated[str, typer.Option("--host", help="HTTP/SSE bind host.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", "-p", help="HTTP/SSE bind port.")] = 8765,
    driver: DriverOpt = None,
    adb_serial: AdbSerialOpt = None,
    adb_port: Annotated[
        int | None,
        typer.Option("--adb-port", help="Custom ADB server port (default: IRIS_ADB_SERVER_PORT)."),
    ] = None,
    use_grounder: Annotated[
        bool,
        typer.Option(
            "--grounder/--no-grounder",
            help="Use dedicated Grounder (default) or single-model Planner direct coords.",
        ),
    ] = True,
    grounder_kind: GrounderKindOpt = None,
    grounder_url: GrounderUrlOpt = None,
    grounder_model: GrounderModelOpt = None,
    grounder_preset: GrounderPresetOpt = None,
    molmo_url: MolmoUrlOpt = None,
    vision: VisionOpt = None,
    cache_dir: CacheDirOpt = None,
    trace_dir: TraceDirOpt = None,
    dry_run: DryRunOpt = False,
) -> None:
    """Start the Iris Model Context Protocol (MCP) Server for external AI agents."""
    with _cli_guard():
        run_mcp_server(
            transport=transport,
            host=host,
            port=port,
            driver_kind=driver,
            adb_serial=adb_serial,
            adb_server_port=adb_port,
            grounder_kind=grounder_kind,
            grounder_url=grounder_url or molmo_url,
            grounder_model=grounder_model,
            grounder_preset=grounder_preset,
            use_grounder=use_grounder,
            vision=vision,
            cache_dir=cache_dir,
            trace_dir=trace_dir,
            dry_run=dry_run,
        )


@app.command("install-agent")
def install_agent_cmd(
    target: Annotated[
        AgentTarget,
        typer.Argument(help="Target agent: antigravity | claude | cursor | all."),
    ] = "antigravity",
    server_name: Annotated[
        str,
        typer.Option("--name", help="MCP server key name in mcp_config.json (default: iris)."),
    ] = "iris",
    driver: DriverOpt = None,
    adb_port: AdbPortOpt = None,
    no_grounder: Annotated[
        bool,
        typer.Option("--no-grounder", help="Register MCP server in zero-VRAM --no-grounder mode."),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Preview files that would be written without modifying."),
    ] = False,
    repo_dir: Annotated[
        Path | None,
        typer.Option("--repo-dir", help="Path to Iris repository (auto-detected by default)."),
    ] = None,
    json_output: JsonOpt = False,
) -> None:
    """One-command setup: install the `iris-gui` Skill and register Iris MCP for an AI agent."""
    with _cli_guard(json_output=json_output):
        payload = install_agent_integration(
            target,
            repo_dir=repo_dir,
            server_name=server_name,
            driver=driver,
            adb_port=adb_port,
            no_grounder=no_grounder,
            dry_run=dry_run,
        )
        summary_parts: list[str] = []
        for name, info in payload["targets"].items():
            mcp_note = (
                f"MCP {info['mcp_status']} ({info['mcp_config_path']})"
                if "mcp_status" in info
                else f"Run: {info['mcp_command']}"
            )
            summary_parts.append(
                f"[bold cyan]{name}[/bold cyan]: skill {info['skill_status']} "
                f"({info['skill_path']}); {mcp_note}"
            )
        prefix = "[yellow][DRY RUN][/yellow] " if dry_run else "[bold green]OK[/bold green] "
        render_kv_result(
            payload,
            summary_line=prefix + " | ".join(summary_parts),
            json_output=json_output,
        )

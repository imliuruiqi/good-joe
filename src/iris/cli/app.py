"""Typer CLI exposing Iris primitives and autonomous act() for humans and AI agents."""

from __future__ import annotations

import contextlib
import json
import os
import webbrowser
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, Any

import typer
from dotenv import load_dotenv

os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

from iris.core.config import DriverKind, GrounderKind, IrisConfig, OpenAIGrounderPreset
from iris.core.errors import IrisError, VisionError
from iris.core.geometry import normalized_to_display_pixel
from iris.drivers import create_driver, list_adb_devices
from iris.engine.sync import Agent, Iris, run_sync
from iris.grounders import create_grounder
from iris.mcp_server import McpTransport, run_mcp_server
from iris.serving.molmo import QuantBackend, export_quantized_molmo, run_molmo_server
from iris.trace.server import serve_traces
from iris.trace.viewer import (
    generate_markdown_summary,
    generate_trace_report,
    list_trace_runs,
    load_trace_events,
    summarize_trace,
)

app = typer.Typer(
    name="iris",
    help="Pure-vision, AI-native, local-first GUI automation CLI.",
    no_args_is_help=True,
)
trace_app = typer.Typer(
    name="trace",
    help="Inspect and open interactive HTML trace reports.",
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


@contextlib.contextmanager
def _cli_guard(*, exit_code: int = 1) -> Iterator[None]:
    try:
        yield
    except IrisError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=exit_code) from exc


def _echo_json(payload: Any, *, indent: int | None = None) -> None:
    typer.echo(json.dumps(payload, indent=indent, ensure_ascii=False))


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
) -> None:
    """Check target driver display geometry (Windows/Android) and Grounder server connectivity."""
    with _cli_guard():
        cfg = _load_config()
        resolved_driver_kind = driver or cfg.driver_kind
        resolved_serial = adb_serial if adb_serial is not None else cfg.adb_serial
        resolved_kind = grounder_kind or cfg.grounder_kind
        resolved_url = (
            grounder_url
            or molmo_url
            or (cfg.openai_grounder_url if resolved_kind == "openai" else cfg.molmo_url)
        )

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
        _echo_json(payload, indent=2)


@app.command()
def screenshot(
    out: Annotated[Path, typer.Option("--out", "-o", help="Output PNG path.")] = Path("screen.png"),
    driver: DriverOpt = None,
    adb_serial: AdbSerialOpt = None,
) -> None:
    """Capture the active display screenshot to a PNG file."""
    with _cli_guard():
        client = Iris(**_resolve_session_kwargs(driver_kind=driver, adb_serial=adb_serial))
        shot = client.screenshot()
        out.parent.mkdir(parents=True, exist_ok=True)
        shot.to_pil().save(out, format="PNG")
        _echo_json({"saved": str(out), "width": shot.width, "height": shot.height})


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
) -> None:
    """Locate a UI target and emit JSON coordinates without clicking."""
    with _cli_guard():
        client = Iris(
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
        )
        shot = client.screenshot()
        res = client.ground(target, screenshot=shot)
        px = normalized_to_display_pixel(res.point, shot.display)
        _echo_json(
            {
                "target": target,
                "normalized": res.point.model_dump(),
                "pixel": px.model_dump(),
                "source": res.source,
                "confidence": res.confidence,
                "latency_ms": round(res.latency_ms, 2),
            }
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
    cache_dir: CacheDirOpt = None,
    trace_dir: TraceDirOpt = None,
) -> None:
    """Locate and click a UI target described in natural language."""
    with _cli_guard():
        client = Iris(
            **_resolve_session_kwargs(
                molmo_url=molmo_url,
                grounder_kind=grounder_kind,
                grounder_url=grounder_url,
                driver_kind=driver,
                adb_serial=adb_serial,
                dry_run=dry_run,
                cache_dir=cache_dir,
                trace_dir=trace_dir,
                use_grounder=True,
            )
        )
        action = client.right_click if right else client.double_click if double else client.click
        typer.echo(action(target, verify_change=verify_change).model_dump_json())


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
    dry_run: DryRunOpt = False,
    molmo_url: MolmoUrlOpt = None,
    grounder_kind: GrounderKindOpt = None,
    grounder_url: GrounderUrlOpt = None,
    driver: DriverOpt = None,
    adb_serial: AdbSerialOpt = None,
    cache_dir: CacheDirOpt = None,
) -> None:
    """Type Unicode text into the focused control (or click --target first)."""
    with _cli_guard():
        client = Iris(
            **_resolve_session_kwargs(
                molmo_url=molmo_url,
                grounder_kind=grounder_kind,
                grounder_url=grounder_url,
                driver_kind=driver,
                adb_serial=adb_serial,
                dry_run=dry_run,
                cache_dir=cache_dir,
                use_grounder=target is not None,
            )
        )
        typer.echo(client.type_text(text, target=target, paste=paste).model_dump_json())


@app.command()
def press(
    keys: Annotated[str, typer.Argument(help="Key or chord, e.g. 'enter', 'ctrl+s', or 'back'.")],
    dry_run: DryRunOpt = False,
    driver: DriverOpt = None,
    adb_serial: AdbSerialOpt = None,
) -> None:
    """Press a key or key chord."""
    with _cli_guard():
        client = Iris(
            **_resolve_session_kwargs(driver_kind=driver, adb_serial=adb_serial, dry_run=dry_run)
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
) -> None:
    """Scroll vertically or horizontally."""
    with _cli_guard():
        client = Iris(
            **_resolve_session_kwargs(
                molmo_url=molmo_url,
                grounder_kind=grounder_kind,
                grounder_url=grounder_url,
                driver_kind=driver,
                adb_serial=adb_serial,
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
) -> None:
    """Check whether a visual condition holds on screen (exit 0 if true, 1 if false)."""
    with _cli_guard(exit_code=2):
        client = Iris(
            **_resolve_session_kwargs(
                vision=vision,
                driver_kind=driver,
                adb_serial=adb_serial,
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
) -> None:
    """Assert that a visual condition is currently true."""
    with _cli_guard():
        Iris(
            **_resolve_session_kwargs(
                vision=vision,
                driver_kind=driver,
                adb_serial=adb_serial,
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
    timeout: Annotated[float, typer.Option("--timeout", help="Timeout in seconds.")] = 10.0,
    interval: Annotated[float, typer.Option("--interval", help="Poll interval seconds.")] = 0.5,
) -> None:
    """Poll until a visual condition becomes true or time out."""
    with _cli_guard():
        client = Iris(
            **_resolve_session_kwargs(
                vision=vision,
                driver_kind=driver,
                adb_serial=adb_serial,
                require_vision=True,
            )
        )
        client.wait_for(condition, timeout_s=timeout, poll_interval_s=interval)
        _echo_json({"condition": condition, "passed": True})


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
    use_grounder: Annotated[
        bool,
        typer.Option(
            "--grounder/--no-grounder",
            help="Use dedicated Grounder (default) or single-model Planner direct coords.",
        ),
    ] = True,
    max_steps: Annotated[int, typer.Option("--max-steps", help="Maximum autonomous steps.")] = 15,
    expect: Annotated[
        str | None,
        typer.Option("--expect", help="Post-act visual condition that must be true after finish."),
    ] = None,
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
) -> None:
    """Autonomously execute a multi-step GUI goal using Dual-Model or Single-Model mode."""
    with _cli_guard(exit_code=2):
        kwargs = _resolve_session_kwargs(
            molmo_url=molmo_url,
            grounder_kind=grounder_kind,
            grounder_url=grounder_url,
            grounder_model=grounder_model,
            grounder_preset=grounder_preset,
            driver_kind=driver,
            adb_serial=adb_serial,
            dry_run=dry_run,
            vision=vision,
            cache_dir=cache_dir,
            trace_dir=trace_dir,
            use_grounder=use_grounder,
            require_vision=True,
        )
        if experience_dir is not None:
            kwargs["experience"] = experience_dir
        agent = Agent(**kwargs)
        result = agent.act(goal, max_steps=max_steps, dry_run=dry_run, expect=expect)
        typer.echo(result.model_dump_json())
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
    host: Annotated[str, typer.Option("--host", help="Bind host address.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", "-p", help="Bind TCP port.")] = 8000,
    load_in_4bit: Annotated[
        bool,
        typer.Option("--4bit/--no-4bit", help="Load weights in 4-bit NF4 via bitsandbytes."),
    ] = True,
    cpu_offload: Annotated[
        bool,
        typer.Option(
            "--cpu-offload/--no-cpu-offload",
            help="Allow FP32 CPU offload when VRAM is tight (pass --no-cpu-offload on 12GB+ GPUs).",
        ),
    ] = True,
    max_crops: Annotated[
        int,
        typer.Option(
            "--max-crops",
            help="Maximum 378x378 ViT image crops (default: 6; keeps 100% dense IDE accuracy).",
        ),
    ] = 6,
    early_stop: Annotated[
        bool,
        typer.Option(
            "--early-stop/--no-early-stop",
            help="Stop generation right after `no_more_points` token (cuts ~65% decode latency).",
        ),
    ] = True,
    dual_path_int4: Annotated[
        bool,
        typer.Option(
            "--dual-path-int4/--no-dual-path-int4",
            help="Use CUDA TinyGEMM INT4 for decode + bnb4 for prefill (~435ms, ~11GB VRAM).",
        ),
    ] = False,
    kv_prefix_cache: Annotated[
        bool,
        typer.Option(
            "--kv-prefix-cache/--no-kv-prefix-cache",
            help="Cache image KV-prefix in O(1) across repeated queries on the same screen.",
        ),
    ] = False,
    quant_backend: Annotated[
        str | None,
        typer.Option(
            "--quant-backend",
            help="Quantization backend: 'bnb4' (default), 'torchao-fp8' (Linux adv), or 'none'.",
        ),
    ] = None,
    compile_model: Annotated[
        bool,
        typer.Option(
            "--compile/--no-compile",
            help="Enable PyTorch Inductor/Triton compilation (advanced Linux/WSL2 hosting only).",
        ),
    ] = False,
) -> None:
    """Start the native local MolmoPoint-GUI-8B HTTP grounding server (Windows & Linux)."""
    with _cli_guard():
        cfg = _load_config()
        resolved_model = model_path or cfg.molmo_model_path
        resolved_qb: QuantBackend | None = None
        if quant_backend is not None:
            if quant_backend not in ("bnb4", "torchao-fp8", "none"):
                raise typer.BadParameter(
                    "Must be one of: bnb4, torchao-fp8, none", param_hint="--quant-backend"
                )
            resolved_qb = quant_backend  # type: ignore[assignment]
        run_molmo_server(
            model_path=resolved_model,
            host=host,
            port=port,
            load_in_4bit=load_in_4bit,
            cpu_offload=cpu_offload,
            max_crops=max_crops,
            early_stop=early_stop,
            dual_path_int4=dual_path_int4,
            kv_prefix_cache=kv_prefix_cache,
            quant_backend=resolved_qb,
            compile_model=compile_model,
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


def _resolve_trace_target(
    target_path: Path | None, trace_root: Path | None
) -> tuple[Path, Path | None]:
    """Resolve CLI input to `(server_root, selected_run_dir_or_None)`.

    Supports:
    - Omitted path: returns configured trace root + latest run (if any).
    - File (`trace.jsonl` / `report.html`): returns parent's parent + run dir.
    - Single run directory (contains `trace.jsonl`): returns parent + run dir.
    - Root trace directory (no direct `trace.jsonl`): returns directory + None (opens Hub `/`).
    """
    if target_path is not None:
        if not target_path.exists():
            raise IrisError(f"Trace path does not exist: {target_path}")
        resolved = target_path.resolve()
        if resolved.is_file():
            run_dir = resolved.parent
            return run_dir.parent, run_dir
        if (resolved / "trace.jsonl").exists():
            return resolved.parent, resolved
        return resolved, None

    cfg = _load_config()
    root = (trace_root or cfg.trace_dir or cfg.trace.output_dir).resolve()
    if not root.exists():
        raise IrisError(f"No trace runs found under {root}")
    candidates = [
        p for p in root.iterdir() if p.is_dir() and (p / "trace.jsonl").exists()
    ]
    if not candidates:
        return root, None
    latest = max(candidates, key=lambda p: (p / "trace.jsonl").stat().st_mtime)
    return root, latest


@trace_app.command("list")
def trace_list(trace_dir: TraceDirOpt = None) -> None:
    """List recorded trace runs with step count, latency, token usage, and drift KPIs."""
    with _cli_guard():
        cfg = _load_config()
        root = trace_dir or cfg.trace_dir or cfg.trace.output_dir
        runs = list_trace_runs(root)
        items = [{"run_dir": r["run_dir"], "summary": r["summary"]} for r in runs]
        _echo_json(items, indent=2)


@trace_app.command("view")
def trace_view(
    run_dir: Annotated[
        Path | None,
        typer.Argument(
            help="Trace run dir, root traces folder, trace.jsonl, or report.html (default: latest)."
        ),
    ] = None,
    trace_dir: TraceDirOpt = None,
    no_open: Annotated[
        bool,
        typer.Option(
            "--no-open",
            help="Generate report.html and summary.md without starting a server or browser.",
        ),
    ] = False,
    serve: Annotated[
        bool,
        typer.Option(
            "--serve/--no-serve",
            help="Serve traces over local HTTP with Trace Hub & multi-run switching.",
        ),
    ] = True,
    open_index: Annotated[
        bool,
        typer.Option(
            "--index",
            help="Open the Trace Hub root page (/) instead of jumping straight to the latest run.",
        ),
    ] = False,
    allow_index: Annotated[
        bool,
        typer.Option(
            "--allow-index/--no-allow-index",
            help="Allow listing available runs on GET / and GET /api/runs (default: enabled).",
        ),
    ] = True,
    port: Annotated[
        int,
        typer.Option(
            "--port",
            "-p",
            help="Preferred local HTTP port for the Trace Viewer (auto-falls back if busy).",
        ),
    ] = 9323,
) -> None:
    """Build and open the interactive HTML Trace Viewer, Trace Hub, and `summary.md`."""
    with _cli_guard():
        server_root, target_run = _resolve_trace_target(run_dir, trace_dir)
        report_path: Path | None = None
        summary_path: Path | None = None
        summary: dict[str, Any] | None = None
        if target_run is not None:
            report_path = generate_trace_report(target_run)
            summary_path = generate_markdown_summary(target_run)
            summary = summarize_trace(load_trace_events(target_run))

        if no_open:
            if target_run is not None:
                _echo_json(
                    {
                        "report": str(report_path),
                        "summary_md": str(summary_path),
                        "summary": summary,
                    },
                    indent=2,
                )
            else:
                runs = list_trace_runs(server_root)
                _echo_json(
                    {"trace_root": str(server_root), "run_count": len(runs)},
                    indent=2,
                )
            return
        if not serve:
            if report_path is not None:
                webbrowser.open(report_path.resolve().as_uri())
                _echo_json(
                    {
                        "report": str(report_path),
                        "summary_md": str(summary_path),
                        "summary": summary,
                    },
                    indent=2,
                )
                return
            raise IrisError(
                f"No single trace run found under {server_root}; omit --no-serve to open the Hub."
            )
        initial_run = None if (open_index or target_run is None) else target_run.name
        server, viewer_url = serve_traces(
            server_root,
            initial_run=initial_run,
            port=port,
            open_browser=True,
            allow_index=allow_index,
        )
        typer.echo(f"Serving Iris Trace Viewer at {viewer_url}")
        if summary_path is not None:
            typer.echo(f"Summary Markdown: {summary_path}")
        typer.echo("Press Ctrl+C to stop.")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            typer.echo("\nTrace Viewer stopped.")
        finally:
            server.server_close()

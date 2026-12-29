"""CLI serving, quantization, MCP server, and agent integration commands."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal

import typer

from iris.cli._format import cli_guard, emit_json, render_kv_result
from iris.cli._options import (
    AdbPortOpt,
    AdbSerialOpt,
    CacheDirOpt,
    DriverOpt,
    DryRunOpt,
    GrounderKindOpt,
    GrounderModelOpt,
    GrounderPresetOpt,
    GrounderUrlOpt,
    JsonOpt,
    MachineOpt,
    MolmoUrlOpt,
    RdpHostOpt,
    RdpPasswordOpt,
    RdpPortOpt,
    RdpUserOpt,
    RemoteTokenOpt,
    RemoteUrlOpt,
    TraceDirOpt,
    VisionOpt,
    load_config,
    resolve_driver_target,
)
from iris.cli.install_agent import AgentTarget, install_agent_integration
from iris.drivers import create_driver
from iris.serving.molmo import (
    MOLMO_PROFILES,
    MolmoProfile,
    QuantBackend,
    export_quantized_molmo,
    resolve_molmo_profile,
    run_molmo_server,
)
from iris.worker import run_worker_server


def run_mcp_server(*args: Any, **kwargs: Any) -> None:
    """Lazily delegate to `iris.mcp_server.run_mcp_server` so `iris worker` needs no MCP deps."""
    from iris.mcp_server import run_mcp_server as _run_mcp_server

    _run_mcp_server(*args, **kwargs)


def register_serving_commands(app: typer.Typer) -> None:
    """Attach `serve-molmo`, `quantize-molmo`, `mcp`, and `install-agent` commands."""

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
        with cli_guard():
            cfg = load_config()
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
            typer.Option(
                "--out", "-o", help="Output dir for the ~6.6 GB pre-quantized checkpoint."
            ),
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
        with cli_guard():
            cfg = load_config()
            resolved_model = model_path or cfg.molmo_model_path
            saved = export_quantized_molmo(resolved_model, output_dir)
            emit_json({"saved": str(saved), "source": resolved_model})

    @app.command("mcp")
    def mcp_cmd(
        transport: Annotated[
            Literal["stdio", "streamable-http", "sse"],
            typer.Option("--transport", help="MCP transport: stdio | streamable-http | sse."),
        ] = "stdio",
        host: Annotated[str, typer.Option("--host", help="HTTP/SSE bind host.")] = "127.0.0.1",
        port: Annotated[int, typer.Option("--port", "-p", help="HTTP/SSE bind port.")] = 8765,
        driver: DriverOpt = None,
        adb_serial: AdbSerialOpt = None,
        adb_port: Annotated[
            int | None,
            typer.Option(
                "--adb-port", help="Custom ADB server port (default: IRIS_ADB_SERVER_PORT)."
            ),
        ] = None,
        machine: MachineOpt = None,
        rdp_host: RdpHostOpt = None,
        rdp_port: RdpPortOpt = None,
        rdp_user: RdpUserOpt = None,
        rdp_password: RdpPasswordOpt = None,
        remote_url: RemoteUrlOpt = None,
        remote_token: RemoteTokenOpt = None,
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
        with cli_guard():
            resolved_driver, resolved_host = resolve_driver_target(
                driver_kind=driver,
                machine=machine,
                rdp_host=rdp_host,
                remote_url=remote_url,
            )

            run_mcp_server(
                transport=transport,
                host=host,
                port=port,
                driver_kind=resolved_driver,
                adb_serial=adb_serial,
                adb_server_port=adb_port,
                rdp_host=resolved_host,
                rdp_port=rdp_port,
                rdp_username=rdp_user,
                rdp_password=rdp_password,
                remote_url=remote_url,
                remote_token=remote_token,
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

    @app.command("worker")
    def worker_cmd(
        host: Annotated[str, typer.Option("--host", help="Bind host address.")] = "0.0.0.0",
        port: Annotated[int, typer.Option("--port", "-p", help="Bind TCP port.")] = 8765,
        token: Annotated[
            str | None,
            typer.Option(
                "--token",
                help="Optional Bearer auth token (default: IRIS_REMOTE__TOKEN).",
            ),
        ] = None,
        driver: DriverOpt = None,
        adb_serial: AdbSerialOpt = None,
        adb_port: AdbPortOpt = None,
    ) -> None:
        """Start the lightweight HTTP worker daemon exposing local DXGI/ADB driver remotely."""
        with cli_guard():
            cfg = load_config().with_overrides(
                driver_kind=driver,
                adb_serial=adb_serial,
                adb_server_port=adb_port,
                remote_token=token,
            )
            local_kind = cfg.driver_kind if cfg.driver_kind not in ("remote", "rdp") else "auto"
            drv = create_driver(
                local_kind,
                config=cfg.driver,
                adb_serial=cfg.adb_serial,
                adb_path=cfg.adb_path,
                adb_server_port=cfg.adb_server_port,
            )
            run_worker_server(drv, host=host, port=port, token=cfg.remote.token)

    @app.command("install-agent")
    def install_agent_cmd(
        target: Annotated[
            AgentTarget,
            typer.Argument(help="Target agent: antigravity | claude | cursor | all."),
        ] = "antigravity",
        server_name: Annotated[
            str,
            typer.Option(
                "--name", help="MCP server key name in mcp_config.json (default: iris)."
            ),
        ] = "iris",
        driver: DriverOpt = None,
        adb_port: AdbPortOpt = None,
        no_grounder: Annotated[
            bool,
            typer.Option(
                "--no-grounder", help="Register MCP server in zero-VRAM --no-grounder mode."
            ),
        ] = False,
        dry_run: Annotated[
            bool,
            typer.Option(
                "--dry-run", help="Preview files that would be written without modifying."
            ),
        ] = False,
        repo_dir: Annotated[
            Path | None,
            typer.Option("--repo-dir", help="Path to Iris repository (auto-detected by default)."),
        ] = None,
        json_output: JsonOpt = False,
    ) -> None:
        """One-command setup: install Iris Skills (`iris-gui`, `iris-sdk`) and register MCP."""
        with cli_guard(json_output=json_output):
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
                skills_map = info.get("skills")
                if isinstance(skills_map, dict) and skills_map:
                    skill_note = ", ".join(
                        f"{s_name} {s_info['status']}" for s_name, s_info in skills_map.items()
                    )
                else:
                    skill_note = f"{info['skill_status']} ({info['skill_path']})"
                summary_parts.append(
                    f"[bold cyan]{name}[/bold cyan]: skills {skill_note}; {mcp_note}"
                )
            prefix = "[yellow][DRY RUN][/yellow] " if dry_run else "[bold green]OK[/bold green] "
            render_kv_result(
                payload,
                summary_line=prefix + " | ".join(summary_parts),
                json_output=json_output,
            )

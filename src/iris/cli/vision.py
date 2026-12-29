"""CLI visual perception, assertion, and autonomous act() commands."""

from __future__ import annotations

import webbrowser
from pathlib import Path
from typing import Annotated

import typer

from iris.cli._format import (
    cli_guard,
    live_status,
    log_live_step,
    render_kv_result,
    render_run_header,
    render_task_result,
)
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
    parse_extract_fields,
    resolve_session_kwargs,
)
from iris.core.config import IrisConfig
from iris.core.errors import IrisError
from iris.engine.sync import Agent, Iris
from iris.trace import LocalArtifactTracer, make_run_name


def register_vision_commands(app: typer.Typer) -> None:
    """Attach VLM perception (`see`, `expect`, `wait-for`) and autonomous `act` commands."""

    @app.command()
    def see(
        condition: Annotated[str, typer.Argument(help="Visual condition.")],
        vision: VisionOpt = None,
        driver: DriverOpt = None,
        adb_serial: AdbSerialOpt = None,
        adb_port: AdbPortOpt = None,
        machine: MachineOpt = None,
        rdp_host: RdpHostOpt = None,
        rdp_port: RdpPortOpt = None,
        rdp_user: RdpUserOpt = None,
        rdp_password: RdpPasswordOpt = None,
        remote_url: RemoteUrlOpt = None,
        remote_token: RemoteTokenOpt = None,
        json_output: JsonOpt = False,
    ) -> None:
        """Check whether a visual condition holds on screen (exit 0 if true, 1 if false)."""
        with cli_guard(exit_code=2, json_output=json_output):
            with Iris(
                **resolve_session_kwargs(
                    vision=vision,
                    driver_kind=driver,
                    adb_serial=adb_serial,
                    adb_port=adb_port,
                    machine=machine,
                    rdp_host=rdp_host,
                    rdp_port=rdp_port,
                    rdp_username=rdp_user,
                    rdp_password=rdp_password,
                    remote_url=remote_url,
                    remote_token=remote_token,
                    require_vision=True,
                )
            ) as client:
                satisfied = client.see(condition)
            badge = "[bold green]TRUE[/bold green]" if satisfied else "[bold red]FALSE[/bold red]"
            render_kv_result(
                {"condition": condition, "satisfied": satisfied},
                summary_line=f"{badge} {condition}",
                json_output=json_output,
            )
            if not satisfied:
                raise typer.Exit(code=1)

    @app.command()
    def expect(
        condition: Annotated[str, typer.Argument(help="Visual condition that must be true.")],
        vision: VisionOpt = None,
        driver: DriverOpt = None,
        adb_serial: AdbSerialOpt = None,
        adb_port: AdbPortOpt = None,
        machine: MachineOpt = None,
        rdp_host: RdpHostOpt = None,
        rdp_port: RdpPortOpt = None,
        rdp_user: RdpUserOpt = None,
        rdp_password: RdpPasswordOpt = None,
        remote_url: RemoteUrlOpt = None,
        remote_token: RemoteTokenOpt = None,
        json_output: JsonOpt = False,
    ) -> None:
        """Assert that a visual condition is currently true."""
        with cli_guard(json_output=json_output):
            with Iris(
                **resolve_session_kwargs(
                    vision=vision,
                    driver_kind=driver,
                    adb_serial=adb_serial,
                    adb_port=adb_port,
                    machine=machine,
                    rdp_host=rdp_host,
                    rdp_port=rdp_port,
                    rdp_username=rdp_user,
                    rdp_password=rdp_password,
                    remote_url=remote_url,
                    remote_token=remote_token,
                    require_vision=True,
                )
            ) as client:
                client.expect(condition)
            render_kv_result(
                {"condition": condition, "passed": True},
                summary_line=f"[bold green]PASS[/bold green] {condition}",
                json_output=json_output,
            )

    @app.command("wait-for")
    def wait_for(
        condition: Annotated[str, typer.Argument(help="Visual condition to wait for.")],
        vision: VisionOpt = None,
        driver: DriverOpt = None,
        adb_serial: AdbSerialOpt = None,
        adb_port: AdbPortOpt = None,
        machine: MachineOpt = None,
        rdp_host: RdpHostOpt = None,
        rdp_port: RdpPortOpt = None,
        rdp_user: RdpUserOpt = None,
        rdp_password: RdpPasswordOpt = None,
        remote_url: RemoteUrlOpt = None,
        remote_token: RemoteTokenOpt = None,
        timeout: Annotated[float, typer.Option("--timeout", help="Timeout in seconds.")] = 10.0,
        interval: Annotated[float, typer.Option("--interval", help="Poll interval seconds.")] = 0.5,
        json_output: JsonOpt = False,
    ) -> None:
        """Poll until a visual condition becomes true or time out."""
        with cli_guard(json_output=json_output):
            with (
                Iris(
                    **resolve_session_kwargs(
                        vision=vision,
                        driver_kind=driver,
                        adb_serial=adb_serial,
                        adb_port=adb_port,
                        machine=machine,
                        rdp_host=rdp_host,
                        rdp_port=rdp_port,
                        rdp_username=rdp_user,
                        rdp_password=rdp_password,
                        remote_url=remote_url,
                        remote_token=remote_token,
                        require_vision=True,
                    )
                ) as client,
                live_status(f"Waiting for {condition!r}...", json_output=json_output),
            ):
                client.wait_for(condition, timeout_s=timeout, poll_interval_s=interval)
            render_kv_result(
                {"condition": condition, "passed": True},
                summary_line=f"[bold green]PASS[/bold green] {condition}",
                json_output=json_output,
            )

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
        max_steps: Annotated[
            int, typer.Option("--max-steps", help="Maximum autonomous steps.")
        ] = 15,
        thinking_budget: Annotated[
            int | None,
            typer.Option(
                "--thinking-budget",
                help="Override Vision Planner thinking token budget (default: 0).",
            ),
        ] = None,
        expect: Annotated[
            str | None,
            typer.Option(
                "--expect", help="Post-act visual condition that must be true after finish."
            ),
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
            typer.Option(
                "--run-name", help="Custom trace run folder name (default: timestamp+goal)."
            ),
        ] = None,
        open_trace: Annotated[
            bool,
            typer.Option(
                "--open-trace", help="Open the HTML trace report in browser when finished."
            ),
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
        with cli_guard(exit_code=2, json_output=json_output):
            output_schema = None
            if extract_fields is not None:
                try:
                    from iris.mcp_server import build_dynamic_extract_schema

                    parsed_fields = parse_extract_fields(extract_fields)
                    output_schema = build_dynamic_extract_schema(parsed_fields)
                except Exception as exc:
                    raise IrisError(f"Invalid --extract-fields: {exc}") from exc

            kwargs = resolve_session_kwargs(
                molmo_url=molmo_url,
                grounder_kind=grounder_kind,
                grounder_url=grounder_url,
                grounder_model=grounder_model,
                grounder_preset=grounder_preset,
                driver_kind=driver,
                adb_serial=adb_serial,
                adb_port=adb_port,
                machine=machine,
                rdp_host=rdp_host,
                rdp_port=rdp_port,
                rdp_username=rdp_user,
                rdp_password=rdp_password,
                remote_url=remote_url,
                remote_token=remote_token,
                dry_run=dry_run,
                vision=vision,
                cache_dir=cache_dir,
                trace_dir=trace_dir,
                use_grounder=use_grounder,
                require_vision=True,
            )
            cfg: IrisConfig = kwargs["config"]
            if thinking_budget is not None:
                cfg = cfg.with_overrides(vision_thinking_budget=thinking_budget)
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
                resolved_run_dir = (
                    tracer.run_dir if isinstance(tracer, LocalArtifactTracer) else None
                )

            render_task_result(result, trace_run_dir=resolved_run_dir, json_output=json_output)
            if open_trace and resolved_run_dir is not None:
                report_file = resolved_run_dir / "report.html"
                if report_file.exists():
                    webbrowser.open(report_file.resolve().as_uri())
            if not result.succeeded:
                raise typer.Exit(code=1)

"""Typer CLI root assembling Iris action, vision, serving, and trace subcommands."""

from __future__ import annotations

import os
from typing import Any

import typer

os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

from iris.cli._format import cli_guard, live_status, render_doctor
from iris.cli._options import (
    AdbSerialOpt,
    DriverOpt,
    GrounderKindOpt,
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
    load_config,
    parse_extract_fields,
    resolve_driver_target,
)
from iris.cli.actions import register_action_commands
from iris.cli.machines import machine_app
from iris.cli.serving import register_serving_commands
from iris.cli.trace import trace_app
from iris.cli.vision import register_vision_commands
from iris.drivers import create_driver, list_adb_devices
from iris.engine.sync import run_sync
from iris.grounders import create_grounder

# Re-exported for backwards compatibility with internal callers/tests.
_parse_extract_fields = parse_extract_fields

app = typer.Typer(
    name="iris",
    help="Pure-vision, AI-native, local-first GUI automation CLI.",
    no_args_is_help=True,
)
app.add_typer(trace_app, name="trace")
app.add_typer(machine_app, name="machine")
register_action_commands(app)
register_vision_commands(app)
register_serving_commands(app)


@app.command()
def doctor(
    molmo_url: MolmoUrlOpt = None,
    grounder_kind: GrounderKindOpt = None,
    grounder_url: GrounderUrlOpt = None,
    driver: DriverOpt = None,
    adb_serial: AdbSerialOpt = None,
    machine: MachineOpt = None,
    rdp_host: RdpHostOpt = None,
    rdp_port: RdpPortOpt = None,
    rdp_user: RdpUserOpt = None,
    rdp_password: RdpPasswordOpt = None,
    remote_url: RemoteUrlOpt = None,
    remote_token: RemoteTokenOpt = None,
    json_output: JsonOpt = False,
) -> None:
    """Check target driver display geometry (Windows/Android/RDP/Remote) and Grounder."""
    with cli_guard(json_output=json_output):
        resolved_driver, resolved_host = resolve_driver_target(
            driver_kind=driver,
            machine=machine,
            rdp_host=rdp_host,
            remote_url=remote_url,
        )

        cfg = load_config().with_overrides(
            driver_kind=resolved_driver,
            adb_serial=adb_serial,
            rdp_host=resolved_host,
            rdp_port=rdp_port,
            rdp_username=rdp_user,
            rdp_password=rdp_password,
            remote_url=remote_url,
            remote_token=remote_token,
        )
        resolved_driver_kind = cfg.driver_kind
        resolved_serial = cfg.adb_serial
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
                rdp=cfg.rdp,
                remote=cfg.remote,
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

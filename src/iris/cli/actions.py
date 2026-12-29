"""CLI primitive GUI action commands: screenshot, ground, click, type, press, scroll."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from iris.cli._format import cli_guard, live_status, render_action_result, render_kv_result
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
    resolve_session_kwargs,
)
from iris.core.geometry import normalized_to_display_pixel
from iris.engine.sync import Iris


def register_action_commands(app: typer.Typer) -> None:
    """Attach primitive screen capture, grounding, and input commands onto `app`."""

    @app.command()
    def screenshot(
        out: Annotated[
            Path, typer.Option("--out", "-o", help="Output PNG path.")
        ] = Path("screen.png"),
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
        """Capture the active display screenshot to a PNG file."""
        with cli_guard(json_output=json_output):
            with (
                Iris(
                    **resolve_session_kwargs(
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
        machine: MachineOpt = None,
        rdp_host: RdpHostOpt = None,
        rdp_port: RdpPortOpt = None,
        rdp_user: RdpUserOpt = None,
        rdp_password: RdpPasswordOpt = None,
        remote_url: RemoteUrlOpt = None,
        remote_token: RemoteTokenOpt = None,
        cache_dir: CacheDirOpt = None,
        trace_dir: TraceDirOpt = None,
        json_output: JsonOpt = False,
    ) -> None:
        """Locate a UI target and emit coordinates without clicking."""
        with cli_guard(json_output=json_output):
            with (
                Iris(
                    **resolve_session_kwargs(
                        molmo_url=molmo_url,
                        grounder_kind=grounder_kind,
                        grounder_url=grounder_url,
                        grounder_model=grounder_model,
                        grounder_preset=grounder_preset,
                        driver_kind=driver,
                        adb_serial=adb_serial,
                        machine=machine,
                        rdp_host=rdp_host,
                        rdp_port=rdp_port,
                        rdp_username=rdp_user,
                        rdp_password=rdp_password,
                        remote_url=remote_url,
                        remote_token=remote_token,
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
        machine: MachineOpt = None,
        rdp_host: RdpHostOpt = None,
        rdp_port: RdpPortOpt = None,
        rdp_user: RdpUserOpt = None,
        rdp_password: RdpPasswordOpt = None,
        remote_url: RemoteUrlOpt = None,
        remote_token: RemoteTokenOpt = None,
        cache_dir: CacheDirOpt = None,
        trace_dir: TraceDirOpt = None,
        json_output: JsonOpt = False,
    ) -> None:
        """Locate and click a UI target described in natural language."""
        with cli_guard(json_output=json_output):
            with Iris(
                **resolve_session_kwargs(
                    molmo_url=molmo_url,
                    grounder_kind=grounder_kind,
                    grounder_url=grounder_url,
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
                    cache_dir=cache_dir,
                    trace_dir=trace_dir,
                    use_grounder=True,
                )
            ) as client:
                action = (
                    client.right_click
                    if right
                    else client.double_click
                    if double
                    else client.click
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
        machine: MachineOpt = None,
        rdp_host: RdpHostOpt = None,
        rdp_port: RdpPortOpt = None,
        rdp_user: RdpUserOpt = None,
        rdp_password: RdpPasswordOpt = None,
        remote_url: RemoteUrlOpt = None,
        remote_token: RemoteTokenOpt = None,
        cache_dir: CacheDirOpt = None,
        json_output: JsonOpt = False,
    ) -> None:
        """Type Unicode text into the focused control (or click --target first)."""
        with cli_guard(json_output=json_output):
            with Iris(
                **resolve_session_kwargs(
                    molmo_url=molmo_url,
                    grounder_kind=grounder_kind,
                    grounder_url=grounder_url,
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
                    cache_dir=cache_dir,
                    use_grounder=target is not None,
                )
            ) as client:
                res = client.type_text(
                    text, target=target, paste=paste, clear=clear, press_enter=press_enter
                )
            render_action_result(res, json_output=json_output)

    @app.command()
    def press(
        keys: Annotated[
            str, typer.Argument(help="Key or chord, e.g. 'enter', 'ctrl+s', or 'back'.")
        ],
        dry_run: DryRunOpt = False,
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
        """Press a key or key chord."""
        with cli_guard(json_output=json_output):
            with Iris(
                **resolve_session_kwargs(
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
                )
            ) as client:
                res = client.press(keys)
            render_action_result(res, json_output=json_output)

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
        machine: MachineOpt = None,
        rdp_host: RdpHostOpt = None,
        rdp_port: RdpPortOpt = None,
        rdp_user: RdpUserOpt = None,
        rdp_password: RdpPasswordOpt = None,
        remote_url: RemoteUrlOpt = None,
        remote_token: RemoteTokenOpt = None,
        json_output: JsonOpt = False,
    ) -> None:
        """Scroll vertically or horizontally."""
        with cli_guard(json_output=json_output):
            with Iris(
                **resolve_session_kwargs(
                    molmo_url=molmo_url,
                    grounder_kind=grounder_kind,
                    grounder_url=grounder_url,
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
                    use_grounder=target is not None,
                )
            ) as client:
                res = client.scroll(delta_y, target=target, delta_x=delta_x)
            render_action_result(res, json_output=json_output)


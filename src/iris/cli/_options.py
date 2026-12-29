"""Shared CLI Typer option definitions, config loading, and session assembly helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

import typer
from dotenv import load_dotenv

from iris.core.config import DriverKind, GrounderKind, IrisConfig, OpenAIGrounderPreset
from iris.core.errors import MachineError, VisionError
from iris.engine.sync import run_sync
from iris.grounders import create_grounder
from iris.machines import MachineProviderKind, create_machine_provider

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
    typer.Option(
        "--driver",
        help="Target driver: auto | windows | linux | android | rdp | remote (IRIS_DRIVER_KIND).",
    ),
]
MachineOpt = Annotated[
    str | None,
    typer.Option(
        "--machine",
        help="Managed VM name (Hyper-V or VirtualBox; auto-starts, resolves IPv4, uses RDP).",
    ),
]
RdpHostOpt = Annotated[
    str | None,
    typer.Option("--rdp-host", help="Remote Windows RDP host/IP for --driver rdp."),
]
RdpPortOpt = Annotated[
    int | None,
    typer.Option("--rdp-port", help="Remote Windows RDP port (default: 3389)."),
]
RdpUserOpt = Annotated[
    str | None,
    typer.Option("--rdp-user", help="Remote Windows RDP username for --driver rdp."),
]
RdpPasswordOpt = Annotated[
    str | None,
    typer.Option("--rdp-password", help="Remote Windows RDP password for --driver rdp."),
]
RemoteUrlOpt = Annotated[
    str | None,
    typer.Option("--remote-url", help="Remote `iris worker` URL (e.g. http://192.168.1.50:8765)."),
]
RemoteTokenOpt = Annotated[
    str | None,
    typer.Option("--remote-token", help="Optional Bearer token for `iris worker`."),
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


def load_config() -> IrisConfig:
    """Load `.env` into process environment and build `IrisConfig`."""
    load_dotenv(Path.cwd() / ".env")
    return IrisConfig()


def resolve_machine_rdp_host(
    machine: str,
    *,
    provider_kind: MachineProviderKind = "auto",
    timeout_s: float = 120.0,
) -> str:
    """Ensure managed VM `machine` is running and return its active IPv4 address."""
    provider = create_machine_provider(provider_kind)
    info = run_sync(provider.start(machine, wait_for_ip=True, timeout_s=timeout_s))
    if not info.ip_address:
        raise MachineError(
            f"VM {machine!r} ({provider.provider_name}) started without reporting an IPv4 address."
        )
    return info.ip_address


def resolve_driver_target(
    *,
    driver_kind: DriverKind | None = None,
    machine: str | None = None,
    rdp_host: str | None = None,
    remote_url: str | None = None,
) -> tuple[DriverKind | None, str | None]:
    """Resolve effective `(driver_kind, rdp_host)` from CLI target flags."""
    resolved_host = rdp_host
    resolved_driver = driver_kind
    if remote_url is not None and resolved_driver is None:
        resolved_driver = "remote"
    elif machine is not None:
        if resolved_host is None:
            resolved_host = resolve_machine_rdp_host(machine)
        if resolved_driver is None:
            resolved_driver = "rdp"
    elif resolved_host is not None and resolved_driver is None:
        resolved_driver = "rdp"
    return resolved_driver, resolved_host


def resolve_session_kwargs(
    *,
    molmo_url: str | None = None,
    grounder_kind: GrounderKind | None = None,
    grounder_url: str | None = None,
    grounder_model: str | None = None,
    grounder_preset: OpenAIGrounderPreset | None = None,
    driver_kind: DriverKind | None = None,
    adb_serial: str | None = None,
    adb_port: int | None = None,
    machine: str | None = None,
    rdp_host: str | None = None,
    rdp_port: int | None = None,
    rdp_username: str | None = None,
    rdp_password: str | None = None,
    remote_url: str | None = None,
    remote_token: str | None = None,
    dry_run: bool = False,
    vision: str | None = None,
    cache_dir: Path | None = None,
    trace_dir: Path | None = None,
    use_grounder: bool = False,
    require_vision: bool = False,
) -> dict[str, Any]:
    """Assemble keyword arguments for `Iris(...)` / `Agent(...)` from CLI flags + `.env`."""
    resolved_driver, resolved_host = resolve_driver_target(
        driver_kind=driver_kind,
        machine=machine,
        rdp_host=rdp_host,
        remote_url=remote_url,
    )

    cfg = load_config().with_overrides(
        driver_kind=resolved_driver,
        adb_serial=adb_serial,
        adb_server_port=adb_port,
        rdp_host=resolved_host,
        rdp_port=rdp_port,
        rdp_username=rdp_username,
        rdp_password=rdp_password,
        remote_url=remote_url,
        remote_token=remote_token,
        grounder_kind=grounder_kind,
        dry_run=True if dry_run else None,
    )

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


def _split_top_level_commas(text: str) -> list[str]:
    """Split on top-level commas, ignoring commas inside bracketed types like `dict[str, int]`."""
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
    return parts


def parse_extract_fields(raw: str) -> dict[str, str]:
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
            raise ValueError('JSON value must be a non-empty object like {"answer":"int"}')
        return {str(k).strip(): str(v).strip() for k, v in loaded.items()}

    if text.startswith("{") and text.endswith("}"):
        text = text[1:-1].strip()
    if not text:
        raise ValueError("expected 'key:type,...' (e.g. answer:int)")

    fields: dict[str, str] = {}
    for item in _split_top_level_commas(text):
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

"""One-command installer for Iris Agent Skill & MCP Server across AI coding agents."""

from __future__ import annotations

import importlib.resources
import json
import shutil
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Literal

AgentTarget = Literal["antigravity", "claude", "cursor", "all"]


def find_repo_root(start: Path | None = None) -> Path:
    """Locate the Iris repository root containing `skills/iris-gui/SKILL.md`."""
    candidates: list[Path] = []
    if start is not None:
        candidates.append(start.resolve())
    candidates.append(Path.cwd().resolve())
    # Also walk up from this installed source file (editable or repo checkout).
    here = Path(__file__).resolve()
    candidates.extend(here.parents)

    for candidate in candidates:
        if (candidate / "skills" / "iris-gui" / "SKILL.md").is_file():
            return candidate
    raise FileNotFoundError(
        "Could not locate `skills/iris-gui/SKILL.md`. Run this command from the Iris repository "
        "or pass `--repo-dir <path-to-iris>`."
    )


def _locate_bundled_skill_dir(stack: ExitStack) -> Path | None:
    """Locate `skills/iris-gui` bundled inside an installed wheel via `importlib.resources`."""
    try:
        traversable = importlib.resources.files("iris").joinpath("_bundled_skills", "iris-gui")
        if traversable.joinpath("SKILL.md").is_file():
            return stack.enter_context(importlib.resources.as_file(traversable))
    except (FileNotFoundError, ModuleNotFoundError, TypeError):
        return None
    return None


def build_mcp_server_entry(
    repo_dir: Path | None,
    *,
    driver: str | None = None,
    adb_port: int | None = None,
    no_grounder: bool = False,
    server_dry_run: bool = False,
) -> dict[str, Any]:
    """Build a portable `mcpServers.iris` JSON entry.

    Uses `uv run --no-sync --directory <repo_dir> iris mcp` when installed from a local repo
    checkout, or direct `iris mcp` when installed globally from a wheel (e.g. `uv tool install`).
    """
    mcp_flags: list[str] = ["mcp", "--transport", "stdio"]
    if driver:
        mcp_flags.extend(["--driver", driver])
    if adb_port is not None:
        mcp_flags.extend(["--adb-port", str(adb_port)])
    if no_grounder:
        mcp_flags.append("--no-grounder")
    if server_dry_run:
        mcp_flags.append("--dry-run")

    if repo_dir is None:
        return {"command": "iris", "args": mcp_flags}

    args = [
        "run",
        "--no-sync",
        "--directory",
        repo_dir.resolve().as_posix(),
        "iris",
        *mcp_flags,
    ]
    return {"command": "uv", "args": args}


def _merge_mcp_config(
    config_path: Path,
    server_name: str,
    entry: dict[str, Any],
    *,
    dry_run: bool,
) -> str:
    existing: dict[str, Any] = {}
    if config_path.is_file():
        raw = config_path.read_text(encoding="utf-8").strip()
        if raw:
            loaded = json.loads(raw)
            if not isinstance(loaded, dict):
                raise ValueError(f"Expected JSON object in {config_path}")
            existing = loaded

    servers = existing.get("mcpServers")
    if servers is None:
        servers = {}
    elif not isinstance(servers, dict):
        raise ValueError(f"Expected `mcpServers` object in {config_path}")

    action = "updated" if server_name in servers else "added"
    servers[server_name] = entry
    existing["mcpServers"] = servers

    if not dry_run:
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(
            json.dumps(existing, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return action


def _copy_skill_dir(src_skill_dir: Path, dst_skill_dir: Path, *, dry_run: bool) -> str:
    existed = dst_skill_dir.exists()
    if not dry_run:
        dst_skill_dir.parent.mkdir(parents=True, exist_ok=True)
        if dst_skill_dir.exists():
            shutil.rmtree(dst_skill_dir)
        shutil.copytree(src_skill_dir, dst_skill_dir)
    return "updated" if existed else "installed"


def install_agent_integration(
    target: AgentTarget,
    *,
    repo_dir: Path | None = None,
    home_dir: Path | None = None,
    server_name: str = "iris",
    driver: str | None = None,
    adb_port: int | None = None,
    no_grounder: bool = False,
    server_dry_run: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Install the `iris-gui` skill and register the Iris MCP Server for the chosen agent(s)."""
    resolved_home = (home_dir or Path.home()).resolve()

    with ExitStack() as stack:
        resolved_repo: Path | None
        try:
            resolved_repo = find_repo_root(repo_dir)
            src_skill_dir = resolved_repo / "skills" / "iris-gui"
        except FileNotFoundError:
            if repo_dir is not None:
                raise
            bundled = _locate_bundled_skill_dir(stack)
            if bundled is None:
                raise
            resolved_repo = None
            src_skill_dir = bundled

        mcp_entry = build_mcp_server_entry(
            resolved_repo,
            driver=driver,
            adb_port=adb_port,
            no_grounder=no_grounder,
            server_dry_run=server_dry_run,
        )

        targets: list[Literal["antigravity", "claude", "cursor"]] = (
            ["antigravity", "claude", "cursor"] if target == "all" else [target]
        )

        results: dict[str, dict[str, Any]] = {}
        for agent_name in targets:
            if agent_name == "antigravity":
                skill_dst = resolved_home / ".gemini" / "config" / "skills" / "iris-gui"
                mcp_path = resolved_home / ".gemini" / "config" / "mcp_config.json"
                skill_status = _copy_skill_dir(src_skill_dir, skill_dst, dry_run=dry_run)
                mcp_status = _merge_mcp_config(mcp_path, server_name, mcp_entry, dry_run=dry_run)
                results[agent_name] = {
                    "skill_path": str(skill_dst),
                    "skill_status": skill_status,
                    "mcp_config_path": str(mcp_path),
                    "mcp_status": mcp_status,
                }
            elif agent_name == "cursor":
                skill_dst = resolved_home / ".agents" / "skills" / "iris-gui"
                mcp_path = resolved_home / ".cursor" / "mcp.json"
                skill_status = _copy_skill_dir(src_skill_dir, skill_dst, dry_run=dry_run)
                mcp_status = _merge_mcp_config(mcp_path, server_name, mcp_entry, dry_run=dry_run)
                results[agent_name] = {
                    "skill_path": str(skill_dst),
                    "skill_status": skill_status,
                    "mcp_config_path": str(mcp_path),
                    "mcp_status": mcp_status,
                }
            else:
                skill_dst = resolved_home / ".claude" / "skills" / "iris-gui"
                skill_status = _copy_skill_dir(src_skill_dir, skill_dst, dry_run=dry_run)
                cli_cmd = f"{mcp_entry['command']} {' '.join(mcp_entry['args'])}"
                results[agent_name] = {
                    "skill_path": str(skill_dst),
                    "skill_status": skill_status,
                    "mcp_command": f"claude mcp add {server_name} -- {cli_cmd}",
                }

    return {
        "repo_dir": str(resolved_repo) if resolved_repo is not None else None,
        "server_name": server_name,
        "dry_run": dry_run,
        "targets": results,
    }

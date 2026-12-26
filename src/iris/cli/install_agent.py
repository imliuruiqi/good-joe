"""One-command installer for Iris Agent Skill & MCP Server across AI coding agents."""

from __future__ import annotations

import json
import shutil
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


def build_mcp_server_entry(
    repo_dir: Path,
    *,
    driver: str | None = None,
    adb_port: int | None = None,
    no_grounder: bool = False,
    server_dry_run: bool = False,
) -> dict[str, Any]:
    """Build a portable `mcpServers.iris` JSON entry using `uv run --directory`."""
    args = [
        "run",
        "--no-sync",
        "--directory",
        repo_dir.resolve().as_posix(),
        "iris",
        "mcp",
        "--transport",
        "stdio",
    ]
    if driver:
        args.extend(["--driver", driver])
    if adb_port is not None:
        args.extend(["--adb-port", str(adb_port)])
    if no_grounder:
        args.append("--no-grounder")
    if server_dry_run:
        args.append("--dry-run")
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
    resolved_repo = find_repo_root(repo_dir)
    src_skill_dir = resolved_repo / "skills" / "iris-gui"
    resolved_home = (home_dir or Path.home()).resolve()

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
            cli_args = " ".join(mcp_entry["args"])
            results[agent_name] = {
                "skill_path": str(skill_dst),
                "skill_status": skill_status,
                "mcp_command": f"claude mcp add {server_name} -- uv {cli_args}",
            }

    return {
        "repo_dir": str(resolved_repo),
        "server_name": server_name,
        "dry_run": dry_run,
        "targets": results,
    }

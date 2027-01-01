"""One-command installer for Joe Agent Skill & MCP Server across AI coding agents."""

from __future__ import annotations

import importlib.resources
import json
import shutil
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Literal

AgentTarget = Literal["antigravity", "claude", "cursor", "all"]
BUNDLED_SKILL_NAMES: tuple[str, ...] = ("joe-gui", "joe-sdk")


def find_repo_root(start: Path | None = None) -> Path:
    """Locate the Joe repository root containing `skills/joe-gui/SKILL.md`."""
    candidates: list[Path] = []
    if start is not None:
        candidates.append(start.resolve())
    candidates.append(Path.cwd().resolve())
    # Also walk up from this installed source file (editable or repo checkout).
    here = Path(__file__).resolve()
    candidates.extend(here.parents)

    for candidate in candidates:
        if (candidate / "skills" / "joe-gui" / "SKILL.md").is_file():
            return candidate
    raise FileNotFoundError(
        "Could not locate `skills/joe-gui/SKILL.md`. Run this command from the Joe repository "
        "or pass `--repo-dir <path-to-joe>`."
    )


def _locate_bundled_skill_dir(stack: ExitStack, skill_name: str = "joe-gui") -> Path | None:
    """Locate a bundled skill inside an installed wheel via `importlib.resources`."""
    try:
        traversable = importlib.resources.files("joe").joinpath("_bundled_skills", skill_name)
        if traversable.joinpath("SKILL.md").is_file():
            return stack.enter_context(importlib.resources.as_file(traversable))
    except (FileNotFoundError, ModuleNotFoundError, TypeError):
        return None
    return None


def _resolve_skill_sources(
    stack: ExitStack,
    repo_dir: Path | None,
) -> tuple[Path | None, dict[str, Path]]:
    """Resolve source directories for all available Joe skills (repo checkout or wheel bundle)."""
    try:
        resolved_repo = find_repo_root(repo_dir)
    except FileNotFoundError:
        if repo_dir is not None:
            raise
        bundled: dict[str, Path] = {}
        for name in BUNDLED_SKILL_NAMES:
            found = _locate_bundled_skill_dir(stack, name)
            if found is not None:
                bundled[name] = found
        if "joe-gui" not in bundled:
            raise
        return None, bundled

    repo_skills: dict[str, Path] = {}
    for name in BUNDLED_SKILL_NAMES:
        candidate = resolved_repo / "skills" / name
        if (candidate / "SKILL.md").is_file():
            repo_skills[name] = candidate
    return resolved_repo, repo_skills


def _install_skills_into_root(
    skill_sources: dict[str, Path],
    skills_root: Path,
    *,
    dry_run: bool,
) -> dict[str, dict[str, str]]:
    installed: dict[str, dict[str, str]] = {}
    for skill_name, src_dir in skill_sources.items():
        dst_dir = skills_root / skill_name
        status = _copy_skill_dir(src_dir, dst_dir, dry_run=dry_run)
        installed[skill_name] = {"path": str(dst_dir), "status": status}
    return installed


def build_mcp_server_entry(
    repo_dir: Path | None,
    *,
    driver: str | None = None,
    adb_port: int | None = None,
    no_grounder: bool = False,
    server_dry_run: bool = False,
) -> dict[str, Any]:
    """Build a portable `mcpServers.joe` JSON entry.

    Uses `uv run --no-sync --directory <repo_dir> joe mcp` when installed from a local repo
    checkout, or direct `joe mcp` when installed globally from a wheel (e.g. `uv tool install`).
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
        return {"command": "joe", "args": mcp_flags}

    args = [
        "run",
        "--no-sync",
        "--directory",
        repo_dir.resolve().as_posix(),
        "joe",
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
    server_name: str = "joe",
    driver: str | None = None,
    adb_port: int | None = None,
    no_grounder: bool = False,
    server_dry_run: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Install Joe Skills (`joe-gui`, `joe-sdk`) and register the Joe MCP Server."""
    resolved_home = (home_dir or Path.home()).resolve()

    with ExitStack() as stack:
        resolved_repo, skill_sources = _resolve_skill_sources(stack, repo_dir)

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
                skills_root = resolved_home / ".gemini" / "config" / "skills"
                mcp_path = resolved_home / ".gemini" / "config" / "mcp_config.json"
                installed = _install_skills_into_root(skill_sources, skills_root, dry_run=dry_run)
                mcp_status = _merge_mcp_config(mcp_path, server_name, mcp_entry, dry_run=dry_run)
                primary = installed["joe-gui"]
                results[agent_name] = {
                    "skill_path": primary["path"],
                    "skill_status": primary["status"],
                    "skills": installed,
                    "mcp_config_path": str(mcp_path),
                    "mcp_status": mcp_status,
                }
            elif agent_name == "cursor":
                skills_root = resolved_home / ".agents" / "skills"
                mcp_path = resolved_home / ".cursor" / "mcp.json"
                installed = _install_skills_into_root(skill_sources, skills_root, dry_run=dry_run)
                mcp_status = _merge_mcp_config(mcp_path, server_name, mcp_entry, dry_run=dry_run)
                primary = installed["joe-gui"]
                results[agent_name] = {
                    "skill_path": primary["path"],
                    "skill_status": primary["status"],
                    "skills": installed,
                    "mcp_config_path": str(mcp_path),
                    "mcp_status": mcp_status,
                }
            else:
                skills_root = resolved_home / ".claude" / "skills"
                installed = _install_skills_into_root(skill_sources, skills_root, dry_run=dry_run)
                primary = installed["joe-gui"]
                cli_cmd = f"{mcp_entry['command']} {' '.join(mcp_entry['args'])}"
                results[agent_name] = {
                    "skill_path": primary["path"],
                    "skill_status": primary["status"],
                    "skills": installed,
                    "mcp_command": f"claude mcp add {server_name} -- {cli_cmd}",
                }

    return {
        "repo_dir": str(resolved_repo) if resolved_repo is not None else None,
        "server_name": server_name,
        "dry_run": dry_run,
        "targets": results,
    }

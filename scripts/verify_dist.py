"""End-to-end local distribution verification for Joe wheels & sdists.

Validates built artifacts in `dist/` across three isolated consumer setups
completely outside the Joe repository tree:
  1. Artifact inspection (wheel & sdist contents, metadata, entry points, slim sdist).
  2. External `uv` project installing the built `.whl` (SDK, `py.typed` + `mypy --strict`,
     Trace HTML rendering, `pytest11` plugin auto-discovery, MCP stdio 20-tool handshake,
     and optional read-only live desktop capture via `joe doctor` & `joe screenshot`).
  3. Standard `python -m venv` + `pip install` building directly from the `.tar.gz` sdist,
     plus standalone CLI & `joe install-agent` execution outside the repo.

Usage:
    uv run --no-sync python scripts/verify_dist.py
    uv run --no-sync python scripts/verify_dist.py --skip-live-desktop
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import textwrap
import zipfile
from pathlib import Path

EXPECTED_MCP_TOOL_COUNT = 26

CONSUMER_APP_CODE = textwrap.dedent(
    '''\
    """Simulated external consumer app exercising Joe SDK, Trace HTML, Skills & Metadata."""

    from __future__ import annotations

    import asyncio
    import importlib.metadata
    import importlib.resources
    import importlib.util
    import sys
    from pathlib import Path

    from pydantic import BaseModel

    import joe
    from joe import LocalArtifactTracer, PlannedAction, TraceEvent
    from joe.testing import fake_agent


    class InvoiceSummary(BaseModel):
        invoice_id: str
        total: float


    def main() -> None:
        trace_root = Path(sys.argv[1]).resolve()
        expected_venv = Path(sys.argv[2]).resolve()

        joe_file = Path(joe.__file__).resolve()
        if not joe_file.is_relative_to(expected_venv):
            raise AssertionError(
                f"Expected joe to import from {expected_venv}, got {joe_file}"
            )

        dist_version = importlib.metadata.version("good-joe")
        assert joe.__version__ == dist_version, (joe.__version__, dist_version)

        # Verify optional extra metadata (molmo-local) is properly exposed.
        meta = importlib.metadata.metadata("good-joe")
        extras = meta.get_all("Provides-Extra") or []
        assert "molmo-local" in extras, f"Missing molmo-local extra in {extras}"
        reqs = importlib.metadata.requires("good-joe") or []
        molmo_reqs = [r for r in reqs if "molmo-local" in r]
        assert any("torch" in r for r in molmo_reqs), f"Missing torch in {molmo_reqs}"

        # Verify bundled skills are accessible via importlib.resources.
        skills_root = importlib.resources.files("joe").joinpath("_bundled_skills")
        for rel in ("joe-gui/SKILL.md", "joe-gui/references/setup.md", "joe-sdk/SKILL.md"):
            target = skills_root
            for part in rel.split("/"):
                target = target.joinpath(part)
            assert target.is_file(), f"Missing bundled skill file: {rel}"

        # Verify zero PyTorch / CUDA / optional ML packages are installed in the base wheel env.
        forbidden_pkgs = (
            "torch",
            "torchvision",
            "transformers",
            "accelerate",
            "bitsandbytes",
            "einops",
            "fastapi",
        )
        installed_forbidden = [
            pkg for pkg in forbidden_pkgs if importlib.util.find_spec(pkg) is not None
        ]
        assert not installed_forbidden, (
            f"Unexpected optional ML/server packages installed in base env: {installed_forbidden}"
        )

        # Verify zero-GPU consumer gets actionable PyTorch/CUDA guidance for local Molmo serving.
        from joe.core.errors import GroundingError
        from joe.grounders import LocalMolmoGrounder
        from joe.serving import check_local_molmo_dependencies

        try:
            check_local_molmo_dependencies(require_bitsandbytes=True)
        except GroundingError as exc:
            msg = str(exc)
            assert "torch" in msg and "torchvision" in msg and "pytorch.org" in msg, msg
        else:
            raise AssertionError("Expected GroundingError when [molmo-local] is not installed")

        assert asyncio.run(LocalMolmoGrounder().health_check()) is False

        # Exercise offline SDK workflow with typed extraction + fluent assertions.
        with fake_agent(
            see=[True, True],
            plans=[
                PlannedAction(
                    action="finish",
                    reasoning="Invoice confirmed",
                    final_answer="INV-2026-001",
                )
            ],
            extract=[{"invoice_id": "INV-2026-001", "total": 149.99}],
        ) as agent:
            agent.click("Submit invoice").expect("Confirmation dialog visible")
            res = agent.act(
                "Read invoice details",
                output_schema=InvoiceSummary,
            ).expect("Invoice saved")
            assert isinstance(res.output, InvoiceSummary)
            assert res.output.invoice_id == "INV-2026-001"
            assert res.output.total == 149.99

        # Exercise LocalArtifactTracer rendering HTML from wheel-bundled templates.
        from joe.trace import render_index_page

        tracer = LocalArtifactTracer(trace_root, run_name="consumer_smoke")

        async def _emit_trace() -> None:
            await tracer.record(
                TraceEvent(
                    step=1,
                    kind="click",
                    api="agent.click",
                    target="Submit invoice",
                    succeeded=True,
                )
            )
            await tracer.flush()

        asyncio.run(_emit_trace())
        tracer.close()
        run_dir = tracer.run_dir
        report_html = run_dir / "report.html"
        summary_md = run_dir / "summary.md"
        index_html = render_index_page(trace_root)
        assert report_html.is_file() and report_html.stat().st_size > 1000
        assert summary_md.is_file() and "Submit invoice" in summary_md.read_text(encoding="utf-8")
        assert len(index_html) > 1000 and "<html" in index_html.lower()
        print(
            f"SDK OK: joe {joe.__version__} from {joe_file.parent} "
            f"(trace={report_html.name}, {report_html.stat().st_size} bytes)"
        )


    if __name__ == "__main__":
        main()
    '''
)

CONSUMER_PYTEST_CODE = textwrap.dedent(
    '''\
    """Consumer pytest suite verifying auto-discovered `pytest11` plugin & `joe.testing`."""

    from __future__ import annotations

    import pytest

    from joe import PlannedAction
    from joe.testing import fake_agent


    def test_pytest11_options_registered(pytestconfig: pytest.Config) -> None:
        assert pytestconfig.getoption("--joe-trace") in ("on", "off", "retain-on-failure")
        assert pytestconfig.getoption("--joe-dry-run") is False


    def test_offline_workflow_in_pytest() -> None:
        with fake_agent(
            see=[True],
            plans=[PlannedAction(action="finish", reasoning="Done", final_answer="ok")],
        ) as agent:
            res = agent.act("Complete task").expect("Done banner visible")
            assert res.succeeded
            assert res.summary == "ok"
    '''
)

MCP_PROBE_CODE = textwrap.dedent(
    f'''\
    """Spawn `joe mcp --transport stdio` and verify MCP v2 initialize + tools/list handshake."""

    from __future__ import annotations

    import json
    import subprocess
    import sys


    def _send(proc: subprocess.Popen[str], payload: dict[str, object]) -> None:
        assert proc.stdin is not None
        proc.stdin.write(json.dumps(payload) + "\\n")
        proc.stdin.flush()


    def _recv_id(proc: subprocess.Popen[str], target_id: int) -> dict[str, object]:
        assert proc.stdout is not None
        while True:
            line = proc.stdout.readline()
            if not line:
                err = proc.stderr.read() if proc.stderr is not None else ""
                raise RuntimeError(f"MCP server closed before id={{target_id}}. stderr:\\n{{err}}")
            line = line.strip()
            if not line:
                continue
            msg = json.loads(line)
            if isinstance(msg, dict) and msg.get("id") == target_id:
                return msg


    def main() -> None:
        joe_exe = sys.argv[1]
        proc = subprocess.Popen(
            [joe_exe, "mcp", "--transport", "stdio", "--no-grounder", "--dry-run"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        try:
            _send(
                proc,
                {{
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {{
                        "protocolVersion": "2024-11-05",
                        "capabilities": {{}},
                        "clientInfo": {{"name": "joe-dist-verify", "version": "0.1.0"}},
                    }},
                }},
            )
            init_resp = _recv_id(proc, 1)
            assert "result" in init_resp, init_resp

            _send(proc, {{"jsonrpc": "2.0", "method": "notifications/initialized"}})
            _send(proc, {{"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {{}}}})
            tools_resp = _recv_id(proc, 2)
            result = tools_resp.get("result")
            assert isinstance(result, dict), tools_resp
            tools = result.get("tools")
            assert isinstance(tools, list), tools_resp
            names = [t["name"] for t in tools if isinstance(t, dict) and "name" in t]
            expected = {EXPECTED_MCP_TOOL_COUNT}
            if len(names) != expected:
                raise AssertionError(
                    f"Expected {{expected}} MCP tools, got {{len(names)}}: {{names}}"
                )
            for required in (
                "joe_screenshot",
                "joe_act",
                "joe_batch",
                "joe_launch_app",
                "joe_machine_list",
            ):
                assert required in names, f"Missing MCP tool {{required}}"
            print(f"MCP OK: {{len(names)}} tools advertised over stdio")
        finally:
            if proc.stdin is not None:
                proc.stdin.close()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)


    if __name__ == "__main__":
        main()
    '''
)


def _clean_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Return a clean environment detached from the Joe repo virtualenv."""
    env = os.environ.copy()
    env.pop("VIRTUAL_ENV", None)
    if extra:
        env.update(extra)
    return env


def _run(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str] | None = None,
    label: str,
) -> subprocess.CompletedProcess[str]:
    print(f"  -> [{label}] {' '.join(cmd)}")
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=_clean_env() if env is None else env,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({label}, exit={proc.returncode}): {' '.join(cmd)}\n"
            f"--- STDOUT ---\n{proc.stdout}\n"
            f"--- STDERR ---\n{proc.stderr}"
        )
    return proc


def _venv_bin(venv_dir: Path, name: str) -> Path:
    if platform.system() == "Windows":
        return venv_dir / "Scripts" / f"{name}.exe"
    return venv_dir / "bin" / name


def _locate_artifacts(dist_dir: Path) -> tuple[Path, Path]:
    wheels = sorted(dist_dir.glob("*.whl"))
    sdists = sorted(dist_dir.glob("*.tar.gz"))
    if len(wheels) != 1 or len(sdists) != 1:
        raise FileNotFoundError(
            f"Expected exactly 1 wheel and 1 sdist in {dist_dir}; "
            f"found wheels={[w.name for w in wheels]}, sdists={[s.name for s in sdists]}"
        )
    return wheels[0].resolve(), sdists[0].resolve()


def verify_artifacts(wheel_path: Path, sdist_path: Path) -> None:
    """Inspect wheel and sdist contents, metadata, entry points, and exclusion rules."""
    print(f"\n[1/4] Inspecting artifacts in {wheel_path.parent}")
    with zipfile.ZipFile(wheel_path) as zf:
        names = set(zf.namelist())
        required_wheel_files = [
            "joe/__init__.py",
            "joe/py.typed",
            "joe/trace/_report_template.html",
            "joe/trace/_index_template.html",
            "joe/_bundled_skills/joe-gui/SKILL.md",
            "joe/_bundled_skills/joe-gui/references/setup.md",
            "joe/_bundled_skills/joe-sdk/SKILL.md",
        ]
        for req in required_wheel_files:
            if req not in names:
                raise AssertionError(f"Wheel missing required file: {req}")

        ep_file = next((n for n in names if n.endswith(".dist-info/entry_points.txt")), None)
        if ep_file is None:
            raise AssertionError("Wheel missing entry_points.txt")
        ep_text = zf.read(ep_file).decode("utf-8")
        if "joe = joe.cli.app:app" not in ep_text:
            raise AssertionError(f"Missing CLI console_script in entry_points.txt:\n{ep_text}")
        if "joe = joe.testing.pytest_plugin" not in ep_text:
            raise AssertionError(f"Missing pytest11 entry point in entry_points.txt:\n{ep_text}")

        meta_file = next((n for n in names if n.endswith(".dist-info/METADATA")), None)
        if meta_file is None:
            raise AssertionError("Wheel missing METADATA")
        meta_text = zf.read(meta_file).decode("utf-8")
        if "Provides-Extra: molmo-local" not in meta_text:
            raise AssertionError("Wheel METADATA missing Provides-Extra: molmo-local")

    with tarfile.open(sdist_path, "r:gz") as tf:
        sdist_names = tf.getnames()
        for forbidden in ("experiments/", "trace-ui/", "/.env", "__pycache__"):
            hits = [n for n in sdist_names if forbidden in n]
            if hits:
                raise AssertionError(f"Sdist contains forbidden path `{forbidden}`: {hits[:3]}")
        for expected_suffix in (
            "/pyproject.toml",
            "/README.md",
            "/LICENSE",
            "/src/joe/py.typed",
            "/src/joe/trace/_report_template.html",
            "/skills/joe-gui/SKILL.md",
            "/skills/joe-sdk/SKILL.md",
        ):
            if not any(n.endswith(expected_suffix) for n in sdist_names):
                raise AssertionError(f"Sdist missing `{expected_suffix}`")

    print(
        f"  OK: wheel={wheel_path.name} ({wheel_path.stat().st_size / 1024:.1f} KB, "
        f"{len(names)} files), sdist={sdist_path.name} "
        f"({sdist_path.stat().st_size / 1024:.1f} KB, {len(sdist_names)} files)"
    )


def verify_uv_wheel_consumer(
    wheel_path: Path,
    sandbox_root: Path,
    *,
    skip_live_desktop: bool,
) -> None:
    """Simulate a real external `uv` project adding the Joe wheel."""
    print("\n[2/4] Simulating external `uv` project installing .whl")
    project_dir = sandbox_root / "consumer-uv"
    project_dir.mkdir(parents=True, exist_ok=True)
    trace_dir = project_dir / "consumer_traces"

    _run(["uv", "init", "--no-readme", "--python", "3.12"], cwd=project_dir, label="uv init")
    _run(["uv", "add", str(wheel_path)], cwd=project_dir, label="uv add wheel")
    _run(["uv", "add", "--dev", "pytest", "mypy"], cwd=project_dir, label="uv add dev deps")

    (project_dir / "consumer_app.py").write_text(CONSUMER_APP_CODE, encoding="utf-8")
    tests_dir = project_dir / "tests"
    tests_dir.mkdir(exist_ok=True)
    (tests_dir / "test_consumer_qa.py").write_text(CONSUMER_PYTEST_CODE, encoding="utf-8")
    (project_dir / "mcp_probe.py").write_text(MCP_PROBE_CODE, encoding="utf-8")

    venv_dir = project_dir / ".venv"
    joe_exe = _venv_bin(venv_dir, "joe")

    sdk_res = _run(
        ["uv", "run", "python", "consumer_app.py", str(trace_dir), str(venv_dir)],
        cwd=project_dir,
        label="SDK + Trace + Skills",
    )
    print(f"  {sdk_res.stdout.strip()}")

    _run(
        ["uv", "run", "mypy", "--strict", "consumer_app.py"],
        cwd=project_dir,
        label="mypy --strict (py.typed)",
    )
    print("  mypy OK: consumer_app.py passed strict typing against installed py.typed")

    fixtures_res = _run(
        ["uv", "run", "pytest", "--fixtures", "-q"],
        cwd=project_dir,
        label="pytest11 fixture discovery",
    )
    for fixture_name in ("agent", "joe_agent"):
        if fixture_name not in fixtures_res.stdout:
            raise AssertionError(f"pytest11 fixture `{fixture_name}` not auto-discovered")

    _run(
        ["uv", "run", "pytest", "-q", "--joe-trace=on", f"--joe-trace-dir={trace_dir}"],
        cwd=project_dir,
        label="pytest suite execution",
    )
    print("  pytest OK: pytest11 plugin auto-discovered & tests passed")

    trace_list = _run(
        ["uv", "run", "joe", "trace", "list", "--trace-dir", str(trace_dir)],
        cwd=project_dir,
        label="joe trace list",
    )
    if "consumer_smoke" not in trace_list.stdout:
        raise AssertionError(f"Expected consumer_smoke in `joe trace list`:\n{trace_list.stdout}")

    mcp_res = _run(
        ["uv", "run", "python", "mcp_probe.py", str(joe_exe)],
        cwd=project_dir,
        label=f"MCP stdio {EXPECTED_MCP_TOOL_COUNT}-tool handshake",
    )
    print(f"  {mcp_res.stdout.strip()}")

    _verify_missing_molmo_cli_and_worker(project_dir, joe_exe)

    if not skip_live_desktop and platform.system() == "Windows":
        _verify_live_windows_readonly(project_dir)
    else:
        print("  Live desktop check skipped.")


def _verify_missing_molmo_cli_and_worker(project_dir: Path, joe_exe: Path) -> None:
    """Verify `joe serve-molmo` clean missing-PyTorch hint and `joe worker /health`."""
    serve_proc = subprocess.run(
        [str(joe_exe), "serve-molmo", "--model-path", "nonexistent-model"],
        cwd=str(project_dir),
        env=_clean_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
    )
    combined = (serve_proc.stdout + "\n" + serve_proc.stderr).strip()
    if serve_proc.returncode == 0:
        raise AssertionError("Expected `joe serve-molmo` to fail without [molmo-local]")
    if "pytorch.org" not in combined or "Traceback (most recent call last)" in combined:
        raise AssertionError(
            f"Unexpected `joe serve-molmo` error output (want clean guidance):\n{combined}"
        )
    print("  CLI OK: `joe serve-molmo` exited cleanly with PyTorch/CUDA install guidance")

    worker_probe = textwrap.dedent(
        """\
        import subprocess, sys, time, httpx

        port = 18766
        token = "dist-verify-token"
        proc = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import sys; from joe.cli.app import app; "
                "sys.argv = ['joe', *sys.argv[1:]]; app()",
                "worker",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--token",
                token,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        try:
            deadline = time.monotonic() + 15.0
            last_err = None
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    err = proc.stderr.read() if proc.stderr else ""
                    raise RuntimeError(f"joe worker exited early ({proc.returncode}):\\n{err}")
                try:
                    resp = httpx.get(
                        f"http://127.0.0.1:{port}/health",
                        headers={"Authorization": f"Bearer {token}"},
                        timeout=2.0,
                    )
                    if resp.status_code == 200:
                        data = resp.json()
                        assert data.get("status") == "ok", data
                        print(f"Worker OK: {data.get('driver')} ({data.get('capture_backend')})")
                        sys.exit(0)
                    last_err = f"HTTP {resp.status_code}: {resp.text}"
                except Exception as exc:
                    last_err = str(exc)
                time.sleep(0.25)
            raise RuntimeError(f"Timed out waiting for joe worker /health: {last_err}")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
            if proc.stderr is not None:
                proc.stderr.close()
        """
    )
    probe_path = project_dir / "worker_probe.py"
    probe_path.write_text(worker_probe, encoding="utf-8")
    worker_res = _run(
        ["uv", "run", "python", str(probe_path)],
        cwd=project_dir,
        label="joe worker /health",
    )
    print(f"  {worker_res.stdout.strip()}")


def _verify_live_windows_readonly(project_dir: Path) -> None:
    """Run safe read-only `joe doctor` and `joe screenshot` checks on Windows."""
    doctor_res = _run(
        ["uv", "run", "joe", "doctor", "--json"],
        cwd=project_dir,
        label="live Windows joe doctor",
    )
    doctor_data = json.loads(doctor_res.stdout)
    display = doctor_data.get("display", {})
    width = int(display.get("width", 0))
    height = int(display.get("height", 0))
    if width <= 0 or height <= 0:
        raise AssertionError(f"Invalid live display geometry from joe doctor: {doctor_data}")
    backend = doctor_data.get("capture_backend")

    shot_path = project_dir / "live_desktop.png"
    _run(
        ["uv", "run", "joe", "screenshot", "--out", str(shot_path), "--json"],
        cwd=project_dir,
        label="live Windows joe screenshot",
    )
    if not shot_path.is_file() or shot_path.stat().st_size < 1024:
        raise AssertionError(f"Invalid screenshot output at {shot_path}")
    sig = shot_path.read_bytes()[:8]
    if sig != b"\x89PNG\r\n\x1a\n":
        raise AssertionError(f"Captured file is not a valid PNG: {sig!r}")
    print(
        f"  Live Windows OK: {width}x{height} via {backend}, "
        f"screenshot={shot_path.stat().st_size / 1024:.1f} KB"
    )


def verify_pip_sdist_and_standalone_cli(sdist_path: Path, sandbox_root: Path) -> Path:
    """Install from `.tar.gz` via standard `python -m venv` + `pip` and verify imports."""
    print("\n[3/4] Simulating standard `venv` + `pip install` from .tar.gz sdist")
    venv_dir = sandbox_root / "consumer-pip-sdist"
    _run([sys.executable, "-m", "venv", str(venv_dir)], cwd=sandbox_root, label="python -m venv")

    pip_exe = _venv_bin(venv_dir, "pip")
    py_exe = _venv_bin(venv_dir, "python")
    joe_exe = _venv_bin(venv_dir, "joe")

    _run([str(pip_exe), "install", str(sdist_path)], cwd=sandbox_root, label="pip install sdist")

    check_code = (
        "import importlib.resources, pathlib, joe; "
        f"p = pathlib.Path(joe.__file__).resolve(); "
        f"assert p.is_relative_to(pathlib.Path(r'{venv_dir.resolve()}')); "
        "r = importlib.resources.files('joe'); "
        "assert r.joinpath('_bundled_skills', 'joe-gui', 'SKILL.md').is_file(); "
        "assert r.joinpath('_bundled_skills', 'joe-sdk', 'SKILL.md').is_file(); "
        "assert r.joinpath('trace', '_report_template.html').is_file(); "
        "print(f'pip/sdist OK: joe {joe.__version__} from {p.parent}')"
    )
    res = _run([str(py_exe), "-c", check_code], cwd=sandbox_root, label="verify sdist install")
    print(f"  {res.stdout.strip()}")
    return joe_exe


def verify_standalone_cli_outside_repo(joe_exe: Path, sandbox_root: Path) -> None:
    """Verify standalone CLI & `joe install-agent` outside any Joe repo checkout."""
    print("\n[4/4] Verifying standalone CLI & `joe install-agent` outside repo")
    isolated_cwd = sandbox_root / "unrelated-cwd"
    isolated_cwd.mkdir(parents=True, exist_ok=True)
    fake_home = sandbox_root / "fake-home"
    fake_home.mkdir(parents=True, exist_ok=True)

    env = _clean_env({"HOME": str(fake_home), "USERPROFILE": str(fake_home)})

    _run([str(joe_exe), "--help"], cwd=isolated_cwd, env=env, label="joe --help")

    dry_res = _run(
        [str(joe_exe), "install-agent", "all", "--dry-run", "--json"],
        cwd=isolated_cwd,
        env=env,
        label="joe install-agent --dry-run",
    )
    dry_payload = json.loads(dry_res.stdout)
    if dry_payload.get("repo_dir") is not None:
        raise AssertionError(
            f"Expected bundled wheel mode (repo_dir=None), got: {dry_payload['repo_dir']}"
        )
    if dry_payload.get("dry_run") is not True:
        raise AssertionError(f"Expected dry_run=True, got: {dry_payload}")

    real_res = _run(
        [str(joe_exe), "install-agent", "all", "--no-grounder", "--json"],
        cwd=isolated_cwd,
        env=env,
        label="joe install-agent into fake HOME",
    )
    real_payload = json.loads(real_res.stdout)
    if real_payload.get("repo_dir") is not None:
        raise AssertionError(f"Expected repo_dir=None, got: {real_payload}")

    ag_gui = fake_home / ".gemini" / "config" / "skills" / "joe-gui" / "SKILL.md"
    ag_sdk = fake_home / ".gemini" / "config" / "skills" / "joe-sdk" / "SKILL.md"
    ag_mcp = fake_home / ".gemini" / "config" / "mcp_config.json"
    cursor_gui = fake_home / ".agents" / "skills" / "joe-gui" / "SKILL.md"
    cursor_sdk = fake_home / ".agents" / "skills" / "joe-sdk" / "SKILL.md"
    cursor_mcp = fake_home / ".cursor" / "mcp.json"
    claude_gui = fake_home / ".claude" / "skills" / "joe-gui" / "SKILL.md"
    claude_sdk = fake_home / ".claude" / "skills" / "joe-sdk" / "SKILL.md"
    for expected_path in (
        ag_gui,
        ag_sdk,
        ag_mcp,
        cursor_gui,
        cursor_sdk,
        cursor_mcp,
        claude_gui,
        claude_sdk,
    ):
        if not expected_path.is_file():
            raise AssertionError(f"install-agent did not create expected file: {expected_path}")

    mcp_cfg = json.loads(ag_mcp.read_text(encoding="utf-8"))
    joe_entry = mcp_cfg["mcpServers"]["joe"]
    if joe_entry["command"] != "joe":
        raise AssertionError(f"Expected standalone `joe` command in wheel mode, got: {joe_entry}")
    if "--no-grounder" not in joe_entry["args"]:
        raise AssertionError(f"Expected --no-grounder flag in MCP args, got: {joe_entry}")
    print("  Standalone CLI OK: bundled skills installed & direct `joe mcp` config generated")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify built Joe wheel and sdist packages.")
    parser.add_argument(
        "--dist-dir",
        type=Path,
        default=Path("dist"),
        help="Directory containing built .whl and .tar.gz artifacts (default: dist).",
    )
    parser.add_argument(
        "--skip-live-desktop",
        action="store_true",
        help="Skip read-only live Windows desktop checks (joe doctor + joe screenshot).",
    )
    parser.add_argument(
        "--keep-temp",
        action="store_true",
        help="Keep temporary simulated consumer directories for manual inspection.",
    )
    args = parser.parse_args(argv)

    wheel_path, sdist_path = _locate_artifacts(args.dist_dir)
    verify_artifacts(wheel_path, sdist_path)

    tmp_dir = Path(tempfile.mkdtemp(prefix="joe-dist-verify-"))
    try:
        verify_uv_wheel_consumer(
            wheel_path,
            tmp_dir,
            skip_live_desktop=args.skip_live_desktop,
        )
        joe_exe = verify_pip_sdist_and_standalone_cli(sdist_path, tmp_dir)
        verify_standalone_cli_outside_repo(joe_exe, tmp_dir)
    finally:
        if args.keep_temp:
            print(f"\nKept temporary sandbox at: {tmp_dir}")
        else:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            print(f"\nCleaned up temporary sandbox: {tmp_dir}")

    print("\nALL LOCAL PACKAGING & CONSUMER VERIFICATION CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

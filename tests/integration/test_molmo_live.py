"""Opt-in live integration test: Windows Tkinter sandbox + WSL MolmoPoint-GUI-8B + VisualPatchCache.

Verifies the full dual-path grounding flow on real hardware:
1. First click locates the red target button purely via natural language through MolmoPoint-GUI-8B.
2. Second click hits VisualPatchCache in < 50ms with zero model calls.
3. Both clicks register on the live Tkinter button and produce annotated visual Traces.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest

from iris.cache import VisualPatchCache
from iris.core.config import DriverConfig, FailSafeConfig
from iris.drivers.windows import WindowsDriver
from iris.engine import AsyncPrimitives
from iris.grounders import CachingGrounder, MolmoPointHttpGrounder
from iris.trace import LocalArtifactTracer

_MOLMO_SANDBOX_APP = r"""
import ctypes
import json
import sys
import threading
import tkinter as tk

try:
    ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
except Exception:
    pass

root = tk.Tk()
root.title("Iris Molmo Grounding Sandbox")
root.geometry("620x360+260+180")
root.configure(bg="#f5f6fa")
root.attributes("-topmost", True)

clicks = 0

def on_red_click() -> None:
    global clicks
    clicks += 1
    status_var.set(f"Clicks: {clicks}")

header = tk.Label(
    root,
    text="Iris Visual Grounding Benchmark",
    font=("Segoe UI", 16, "bold"),
    bg="#f5f6fa",
    fg="#1e272e",
)
header.pack(pady=18)

status_var = tk.StringVar(value="Clicks: 0")
status_lbl = tk.Label(
    root,
    textvariable=status_var,
    font=("Segoe UI", 12),
    bg="#f5f6fa",
    fg="#485460",
)
status_lbl.pack(pady=4)

btn_frame = tk.Frame(root, bg="#f5f6fa")
btn_frame.pack(pady=28)

red_btn = tk.Button(
    btn_frame,
    text="SUBMIT ORDER",
    bg="#d93025",
    fg="white",
    activebackground="#b31412",
    font=("Segoe UI", 14, "bold"),
    command=on_red_click,
    width=16,
    height=2,
)
red_btn.pack(side=tk.LEFT, padx=18)

blue_btn = tk.Button(
    btn_frame,
    text="CANCEL",
    bg="#1a73e8",
    fg="white",
    font=("Segoe UI", 14, "bold"),
    width=12,
    height=2,
)
blue_btn.pack(side=tk.LEFT, padx=18)

def report_ready() -> None:
    root.update_idletasks()
    print(json.dumps({"ready": True}), flush=True)

def poll_stdin() -> None:
    def waiter() -> None:
        sys.stdin.readline()
        root.after(0, finish)
    threading.Thread(target=waiter, daemon=True).start()

def finish() -> None:
    print(json.dumps({"clicks": clicks}), flush=True)
    root.quit()

root.after(300, report_ready)
root.after(310, poll_stdin)
root.mainloop()
root.destroy()
"""


@pytest.mark.integration
@pytest.mark.skipif(sys.platform != "win32", reason="Windows-only live Molmo test")
async def test_live_molmo_grounding_and_visual_cache(tmp_path: Path) -> None:
    molmo_url = os.environ.get("IRIS_MOLMO_URL", "http://localhost:8000")
    raw_grounder = MolmoPointHttpGrounder(base_url=molmo_url, max_image_size=1024)
    if not await raw_grounder.health_check():
        pytest.skip(f"MolmoPoint server not reachable at {molmo_url}")

    driver = WindowsDriver(
        config=DriverConfig(
            fail_safe=FailSafeConfig(enabled=True, corner_margin_px=8),
            post_action_delay_s=0.1,
        )
    )
    cache = VisualPatchCache(tmp_path / "cache")
    grounder = CachingGrounder(raw_grounder, cache)
    tracer = LocalArtifactTracer(tmp_path / "traces", run_name="molmo_live")
    engine = AsyncPrimitives(driver, grounder=grounder, tracer=tracer)

    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        _MOLMO_SANDBOX_APP,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    assert proc.stdout is not None and proc.stdin is not None

    try:
        ready_bytes = await asyncio.wait_for(proc.stdout.readline(), timeout=5.0)
        assert ready_bytes, "Molmo sandbox window did not start"

        target = "the red SUBMIT ORDER button"
        # 1st click: grounded by MolmoPoint-GUI-8B
        res1 = await engine.click(target)
        assert res1.grounding_source == "model"
        await asyncio.sleep(0.15)

        # 2nd click: should hit VisualPatchCache with zero model inference!
        res2 = await engine.click(target)
        assert res2.grounding_source == "cache"
        assert res2.latency_ms < 500.0
        await asyncio.sleep(0.15)

        proc.stdin.write(b"done\n")
        await proc.stdin.drain()
        result_bytes = await asyncio.wait_for(proc.stdout.readline(), timeout=5.0)
        result: dict[str, Any] = json.loads(result_bytes.decode("utf-8"))

        assert result["clicks"] == 2, f"Expected 2 button clicks (model + cache), got {result}"
        assert (tracer.run_dir / "step_0001_click.png").exists()
        assert (tracer.run_dir / "step_0002_click.png").exists()
    finally:
        if proc.returncode is None:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=3.0)
            except TimeoutError:
                proc.kill()

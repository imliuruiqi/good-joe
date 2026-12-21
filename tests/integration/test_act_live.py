"""Opt-in live end-to-end dual-model `agent.act()` integration test.

Exercises the complete Observe -> Plan (Gemini via pydantic-ai) -> Ground (MolmoPoint-GUI-8B)
-> Act (WindowsDriver) -> Diff/Verify -> Trace loop against a real multi-step Tkinter form window.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest
from dotenv import load_dotenv

from iris.core.config import DriverConfig, FailSafeConfig, IrisConfig
from iris.drivers.windows import WindowsDriver
from iris.engine import AsyncAgent
from iris.grounders import MolmoPointHttpGrounder
from iris.trace import LocalArtifactTracer
from iris.vision import PydanticAIVisionProvider

_ACT_SANDBOX_APP = r"""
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
root.title("Iris Dual-Model Act Sandbox")
root.geometry("+260+160")
root.minsize(640, 520)
root.configure(bg="#ffffff")
root.attributes("-topmost", True)

state = {"submitted": False, "text": ""}

title = tk.Label(
    root,
    text="Iris Project Registration",
    font=("Segoe UI", 18, "bold"),
    bg="#ffffff",
    fg="#111827",
)
title.pack(pady=(22, 12))

lbl = tk.Label(
    root,
    text="Project Name:",
    font=("Segoe UI", 13),
    bg="#ffffff",
    fg="#374151",
)
lbl.pack(pady=(8, 4))

entry = tk.Entry(
    root,
    font=("Segoe UI", 14),
    width=26,
    relief=tk.SOLID,
    bd=2,
)
entry.pack(pady=(0, 18), ipady=6)

banner_var = tk.StringVar(value="Status: Waiting for submission")
banner = tk.Label(
    root,
    textvariable=banner_var,
    font=("Segoe UI", 14, "bold"),
    bg="#f3f4f6",
    fg="#4b5563",
    width=34,
    pady=10,
)

def on_submit() -> None:
    val = entry.get().strip()
    state["submitted"] = True
    state["text"] = val
    banner_var.set(f"CONFIRMED: {val}")
    banner.configure(bg="#16a34a", fg="#ffffff")

submit_btn = tk.Button(
    root,
    text="SUBMIT FORM",
    bg="#dc2626",
    fg="#ffffff",
    activebackground="#b91c1c",
    font=("Segoe UI", 14, "bold"),
    command=on_submit,
    width=18,
    height=2,
)
submit_btn.pack(pady=(4, 18))
banner.pack(pady=(6, 12))

def report_ready() -> None:
    root.update_idletasks()
    print(json.dumps({"ready": True}), flush=True)

def poll_stdin() -> None:
    def waiter() -> None:
        sys.stdin.readline()
        root.after(0, finish)
    threading.Thread(target=waiter, daemon=True).start()

def finish() -> None:
    print(json.dumps(state), flush=True)
    root.quit()

root.after(300, report_ready)
root.after(310, poll_stdin)
root.mainloop()
root.destroy()
"""


@pytest.mark.integration
@pytest.mark.skipif(sys.platform != "win32", reason="Windows-only live dual-model act() test")
async def test_live_dual_model_act_completes_multistep_form(tmp_path: Path) -> None:
    load_dotenv()
    cfg = IrisConfig()
    if not cfg.vision_model:
        pytest.skip("IRIS_VISION_MODEL is not configured")

    grounder = MolmoPointHttpGrounder(base_url=cfg.molmo_url, max_image_size=1024)
    if not await grounder.health_check():
        pytest.skip(f"MolmoPoint server not reachable at {cfg.molmo_url}")

    driver = WindowsDriver(
        config=DriverConfig(
            fail_safe=FailSafeConfig(enabled=True, corner_margin_px=8),
            post_action_delay_s=0.12,
        )
    )
    vision = PydanticAIVisionProvider(cfg.vision_model, max_image_size=1280)
    trace_root = Path(os.environ.get("IRIS_TRACE_DIR", str(tmp_path / "traces")))
    tracer = LocalArtifactTracer(trace_root, run_name="live_act_e2e")
    agent = AsyncAgent(driver, grounder=grounder, vision=vision, tracer=tracer, config=cfg)

    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        _ACT_SANDBOX_APP,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    assert proc.stdout is not None and proc.stdin is not None

    try:
        ready_bytes = await asyncio.wait_for(proc.stdout.readline(), timeout=5.0)
        assert ready_bytes, "Act sandbox window did not start"

        goal = (
            "In the 'Iris Dual-Model Act Sandbox' window, type 'Iris2026' into the "
            "'Project Name' text input box, then click the red 'SUBMIT FORM' button, "
            "and finish once the green 'CONFIRMED: Iris2026' banner is displayed."
        )
        task_res = await agent.act(goal, max_steps=6)

        proc.stdin.write(b"done\n")
        await proc.stdin.drain()
        result_bytes = await asyncio.wait_for(proc.stdout.readline(), timeout=5.0)
        app_state: dict[str, Any] = json.loads(result_bytes.decode("utf-8"))

        assert task_res.succeeded is True, f"act() failed: {task_res.summary}"
        assert app_state["submitted"] is True, f"Form was not submitted: {app_state}"
        assert app_state["text"] == "Iris2026", f"Unexpected text: {app_state}"
        assert tracer.events_path.exists()
    finally:
        if proc.returncode is None:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=3.0)
            except TimeoutError:
                proc.kill()

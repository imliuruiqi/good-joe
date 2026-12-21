"""Opt-in live Windows GUI sandbox integration test.

Spawns an isolated Tkinter subprocess window with a target button and a Unicode text entry,
verifies cross-process WindowsDriver DPI coordinate accuracy, mouse clicking, Chinese+ASCII
Unicode text injection, and visual Trace annotation output.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from iris.core.config import DriverConfig, FailSafeConfig
from iris.core.geometry import display_pixel_to_normalized
from iris.core.types import PixelPoint, TraceEvent
from iris.drivers.windows import WindowsDriver
from iris.trace import LocalArtifactTracer

_SANDBOX_APP_CODE = r"""
import ctypes
import json
import sys
import tkinter as tk

# Match Per-Monitor DPI Awareness v2 so winfo_rootx/y are physical pixels
try:
    ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
except Exception:
    pass

root = tk.Tk()
root.title("Iris Sandbox Target")
root.geometry("480x260+320+240")
root.attributes("-topmost", True)

clicks = 0

def on_click() -> None:
    global clicks
    clicks += 1

btn = tk.Button(
    root,
    text="IRIS TARGET BUTTON",
    bg="#d93025",
    fg="white",
    font=("Segoe UI", 14, "bold"),
    command=on_click,
    width=22,
    height=2,
)
btn.pack(pady=24)

entry = tk.Entry(root, font=("Segoe UI", 14), width=28)
entry.pack(pady=16)

def report_ready() -> None:
    root.update_idletasks()
    payload = {
        "btn": [
            btn.winfo_rootx() + btn.winfo_width() // 2,
            btn.winfo_rooty() + btn.winfo_height() // 2,
        ],
        "entry": [
            entry.winfo_rootx() + entry.winfo_width() // 2,
            entry.winfo_rooty() + entry.winfo_height() // 2,
        ],
    }
    print(json.dumps(payload), flush=True)

def poll_stdin() -> None:
    # Stop when parent sends any line or closes stdin
    import threading
    def waiter() -> None:
        sys.stdin.readline()
        root.after(0, finish)
    threading.Thread(target=waiter, daemon=True).start()

def finish() -> None:
    result = {"clicks": clicks, "text": entry.get()}
    print(json.dumps(result), flush=True)
    root.quit()

root.after(250, report_ready)
root.after(260, poll_stdin)
root.mainloop()
root.destroy()
"""


@pytest.mark.integration
@pytest.mark.skipif(sys.platform != "win32", reason="Windows-only live GUI sandbox test")
async def test_windows_driver_live_tkinter_sandbox(tmp_path: Path) -> None:
    driver = WindowsDriver(
        config=DriverConfig(
            fail_safe=FailSafeConfig(enabled=True, corner_margin_px=8),
            post_action_delay_s=0.08,
        )
    )
    tracer = LocalArtifactTracer(tmp_path, run_name="windows_sandbox")

    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        _SANDBOX_APP_CODE,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    assert proc.stdout is not None and proc.stdin is not None

    try:
        ready_bytes = await asyncio.wait_for(proc.stdout.readline(), timeout=5.0)
        if not ready_bytes:
            raw_err = await proc.stderr.read() if proc.stderr else b""
            err_msg = raw_err.decode("utf-8", errors="replace")
            pytest.fail(f"Sandbox failed to start: {err_msg}")
        coords: dict[str, Any] = json.loads(ready_bytes.decode("utf-8"))

        display = driver.display_info()
        btn_px = PixelPoint(x=int(coords["btn"][0]), y=int(coords["btn"][1]))
        entry_px = PixelPoint(x=int(coords["entry"][0]), y=int(coords["entry"][1]))

        btn_norm = display_pixel_to_normalized(btn_px, display)
        entry_norm = display_pixel_to_normalized(entry_px, display)

        before_shot = await driver.screenshot()
        await driver.click(btn_norm)
        await asyncio.sleep(0.1)
        after_shot = await driver.screenshot()

        await tracer.record(
            TraceEvent(
                step=1,
                kind="click",
                target="IRIS TARGET BUTTON",
                point=btn_norm,
                grounding_source="direct",
                succeeded=True,
            ),
            screenshot=before_shot,
            after_screenshot=after_shot,
        )

        # Click entry and type mixed Chinese + ASCII Unicode text
        await driver.click(entry_norm)
        await asyncio.sleep(0.1)
        expected_text = "你好Iris2026!"
        await driver.type_text(expected_text)
        await asyncio.sleep(0.15)

        proc.stdin.write(b"done\n")
        await proc.stdin.drain()
        result_bytes = await asyncio.wait_for(proc.stdout.readline(), timeout=5.0)
        result: dict[str, Any] = json.loads(result_bytes.decode("utf-8"))

        assert result["clicks"] == 1, f"Expected 1 click, got {result['clicks']}"
        assert result["text"] == expected_text, (
            f"Expected {expected_text!r}, got {result['text']!r}"
        )
        assert (tracer.run_dir / "step_0001_click.png").exists()
        assert (tracer.run_dir / "trace.jsonl").exists()
    finally:
        if proc.returncode is None:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=3.0)
            except TimeoutError:
                proc.kill()

"""Opt-in live X11/Wayland integration test for `LinuxDriver`.

Run on Linux (or headless under `xvfb-run -a -s "-screen 0 1280x720x24"`):
    uv run pytest tests/integration/test_linux_live.py -m integration -v -s
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path

import pytest

from iris.core.types import NormalizedPoint
from iris.drivers.linux import LinuxDriver
from iris.engine.diff import compare_screenshots

_TK_FORM = """
import json, sys, tkinter as tk
out_file = sys.argv[1]
root = tk.Tk()
root.geometry("1280x720+0+0")
root.overrideredirect(True)
root.configure(bg="#1e1e2e")
entry = tk.Entry(root, font=("DejaVu Sans", 24), width=32)
entry.place(x=320, y=220, width=640, height=64)
def on_submit():
    val = entry.get()
    root.configure(bg="#22aa44")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump({"value": val}, f, ensure_ascii=False)
btn = tk.Button(root, text="SUBMIT", font=("DejaVu Sans", 22), command=on_submit)
btn.place(x=520, y=330, width=240, height=70)
root.mainloop()
"""


@pytest.mark.integration
@pytest.mark.asyncio
async def test_linux_driver_live_click_and_chinese_input() -> None:
    platform: str = sys.platform
    if not platform.startswith("linux"):
        pytest.skip("LinuxDriver live test requires Linux.")
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        pytest.skip("No DISPLAY or WAYLAND_DISPLAY available.")

    def _make_temp_json() -> Path:
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
            p = Path(tf.name)
        p.unlink(missing_ok=True)
        return p

    result_path = await asyncio.to_thread(_make_temp_json)
    proc = await asyncio.create_subprocess_exec(sys.executable, "-c", _TK_FORM, str(result_path))
    drv = LinuxDriver()
    try:
        await drv.wait(1.0)
        before = await drv.screenshot()
        await drv.click(NormalizedPoint(x=0.5, y=0.35))
        await drv.wait(0.2)
        expected = "Iris Linux 2026 中文测试"
        await drv.type_text(expected)
        await drv.wait(0.3)
        await drv.click(NormalizedPoint(x=0.5, y=0.507))
        await drv.wait(0.4)
        after = await drv.screenshot()

        diff = compare_screenshots(before, after)
        assert diff.changed, f"Expected Linux GUI to change after submit, got {diff}"
        exists = await asyncio.to_thread(result_path.exists)
        assert exists, "Submit callback did not execute."
        raw_text = await asyncio.to_thread(result_path.read_text, encoding="utf-8")
        assert json.loads(raw_text)["value"] == expected
    finally:
        proc.terminate()
        await proc.wait()
        await asyncio.to_thread(result_path.unlink, missing_ok=True)

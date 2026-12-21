---
name: iris-gui
description: Operate the local desktop via pure-vision GUI grounding and execution using the Iris CLI. Use when an external agent acts as Planner/Verifier and delegates precise GUI pointing, clicking, Unicode typing, shortcuts, and screenshots to Iris.
---

# Iris Desktop GUI Automation Skill

Use the `iris` CLI as your **visual Grounder + OS Executor** while you (the calling AI agent) act as the **Planner & Verifier**.

## Recommended Workflow (Agent as Planner + Iris as Grounder/Executor)

1. **Inspect the environment once**:
   ```bash
   uv run iris doctor
   ```
   Verify `molmo_reachable: true` and note display resolution/DPI.

2. **Observe the current screen**:
   ```bash
   uv run iris screenshot --out .iris_traces/screen.png
   ```
   Read `.iris_traces/screen.png` with your own multimodal vision capability to plan the next step.

3. **Execute grounded actions with specific visual descriptions**:
   Always describe elements visually (text label, color, icon, and rough position on screen).
   ```bash
   # Locate only (JSON with normalized + physical pixel coordinates)
   uv run iris ground "the red SUBMIT ORDER button in the center dialog"

   # Click with optional visual cache and screen-change pre-check
   uv run iris click "the red SUBMIT ORDER button" --verify-change --cache-dir .iris_cache --trace-dir .iris_traces

   # Double-click or right-click
   uv run iris click "the Documents folder icon" --double
   uv run iris click "report.pdf in the file list" --right

   # Type Unicode/Chinese text (optionally clicking a target field first)
   uv run iris type "你好，Iris！" --target "the white Search input box at the top"

   # Keyboard shortcuts & scrolling
   uv run iris press "ctrl+s"
   uv run iris scroll -5 --target "the main document viewport"
   ```

4. **Verify outcome**:
   Capture a fresh screenshot (`uv run iris screenshot --out .iris_traces/after.png`) and inspect it directly to verify the expected state change.

## Environment Variables

Set once to keep commands concise:
- `IRIS_MOLMO_URL`: MolmoPoint HTTP endpoint (default `http://localhost:8000`)
- `IRIS_CACHE_DIR`: Directory for OpenCV visual template cache (e.g. `.iris_cache`)
- `IRIS_TRACE_DIR`: Directory for crosshair-annotated PNG traces (e.g. `.iris_traces`)
- `IRIS_VISION_MODEL`: Optional `pydantic-ai` model string when using `iris see` / `iris expect` / `iris act`

## Safety Notes

- Move the mouse cursor to the **top-left corner** of the primary display at any time to trigger Iris's immediate Fail-Safe abort.
- Never execute destructive or financial actions without explicit user confirmation.

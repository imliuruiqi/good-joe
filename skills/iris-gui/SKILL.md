---
name: iris-gui
description: Operate Windows desktop apps, DirectX/Vulkan games, and Android ADB devices via pure-vision GUI grounding, execution, and visual assertions using Iris MCP Server or CLI. Use when an external AI agent acts as Planner/Verifier and delegates precise GUI actions, screenshots, and QA assertions to Iris.
---

# Iris Pure-Vision GUI & Mobile Automation Skill

Use **Iris** as your local-first **Visual Hand-Eye & QA Executor** (via **MCP Server** preferred, or **CLI** fallback) while you act as the high-level Planner & Verifier.

## Mode 1: MCP Server (Preferred — 19 Native Tools)

Start or register Iris as an MCP v2 server:

```bash
# Windows 4K Desktop & Games (DXGI capture + local MolmoPoint Grounder)
uv run iris mcp --transport stdio

# Android ADB Device (add --no-grounder for zero-VRAM single-model mode, --adb-port if 5037 is busy)
uv run iris mcp --driver android --adb-port 5038 --transport stdio
```

### Available MCP Tools
- **Inspect & Locate**: `iris_display_info`, `iris_screenshot`, `iris_ground`
- **Interact**: `iris_click` (natural language `target` OR normalized `x`/`y`, `button="right"` for right-click / Android long-press), `iris_drag`, `iris_scroll`, `iris_type_text`, `iris_press`, `iris_hold_key`, `iris_wait`
- **Assert & Extract**: `iris_see`, `iris_expect`, `iris_wait_for`, `iris_extract`
- **App / Game Lifecycle**: `iris_launch_app`, `iris_focus_window`, `iris_process_alive`, `iris_close_app`
- **Autonomous Loop**: `iris_act` (supports `expect="..."` post-condition & `dry_run=True`)

## Mode 2: CLI Workflow (Fallback when MCP is not attached)

1. **Check environment once**:
   ```bash
   uv run iris doctor                    # Windows DXGI/GDI + Grounder
   uv run iris doctor --driver android   # Android ADB devices + Grounder
   ```
2. **Capture screen & inspect**:
   ```bash
   uv run iris screenshot --out .iris_traces/screen.png
   ```
3. **Execute grounded actions**:
   ```bash
   uv run iris ground "the red SUBMIT button in the center dialog"
   uv run iris click "the red SUBMIT button" --verify-change --cache-dir .iris_cache
   uv run iris click "report.pdf" --right --dry-run
   uv run iris type "你好，Iris！" --target "Search input box"
   uv run iris press "ctrl+s"
   uv run iris scroll -5 --target "main viewport"
   uv run iris act "Open Settings and enter Battery" --driver android --expect "Battery page is visible"
   ```

## Best Practices (Token Efficiency & Reliability)

- **Describe targets visually**: Include label text, color, icon shape, and approximate location.
- **Scrolling on Android**: ALWAYS use `scroll` (`delta_y < 0` to scroll down, `delta_y > 0` to scroll up) rather than `drag` for lists/feeds so Iris avoids Android's bottom Home navigation gesture bar.
- **Cut Cloud Token Cost**:
  - Set `IRIS_VISION_THINKING_BUDGET=0` to disable thinking tokens on routine Gemini steps (~2× faster, ~65% fewer output tokens).
  - Set `IRIS_CACHE_DIR=.iris_cache` (visual patch cache) and `IRIS_EXPERIENCE_DIR=.iris_experience` (semantic trajectory memory).
  - Prefer `iris_click` / `iris_ground` (local GPU, zero cloud tokens) for deterministic steps, and reserve `iris_see` / `iris_expect` / `iris_extract` for key verification checkpoints.
- **Safety Guardrails**:
  - Use `dry_run=True` / `--dry-run` to preview Plan + Ground + Trace without injecting inputs.
  - On Windows, moving the mouse to the top-left corner, moving the mouse manually between steps, or pressing `Esc` immediately aborts automation.
  - Never execute destructive, account-modifying, or financial actions without explicit user confirmation.

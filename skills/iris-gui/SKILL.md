---
name: iris-gui
description: Operate Windows desktop apps, DirectX/Vulkan games, and Android ADB devices via pure-vision GUI grounding, input execution, and visual QA assertions using the Iris MCP Server or CLI. Use when an AI agent needs to observe a live screen, click/type/scroll non-DOM desktop or mobile UI, launch or smoke-test apps/games, or run autonomous visual tasks.
---

# Iris Pure-Vision GUI & Mobile Automation

Use **Iris** as your local-first **Visual Hand-Eye & QA Executor** while you act as the high-level Planner & Verifier.

> Need installation, MCP registration (Claude Code / Antigravity / Cursor), or troubleshooting? Read [`references/setup.md`](references/setup.md).

## 1. Choose the Right Execution Path

1. **MCP Server attached (Preferred)**: If `iris_*` tools are available in your tool list, call `iris_display_info()` **once** first. It tells you the active driver (`WindowsDriver` / `AndroidDriver`), resolution, `dry_run`, `grounder_configured`, and `vision_configured`.
2. **CLI fallback (No MCP attached)**: Run `iris` commands with `--json` so output is strict, spinner-free JSON.
   - Inside the Iris repo: `uv run iris ... --json`
   - From any other workspace: `uv run --directory <IRIS_REPO> iris ... --json` (or `iris ... --json` if globally installed via `uv tool install`).

## 2. MCP Tool Tiers (Know What Needs Zero API Keys)

- **Tier A — Zero-API / Zero-VRAM Local Tools** (always work locally; no Grounder or Vision API key needed):
  - Observe & Info: `iris_display_info`, `iris_screenshot(max_size=1280, quality=85)`
  - Direct Input: `iris_click(x=..., y=..., button="left"|"right", clicks=1|2)` *(normalized `[0.0, 1.0]` coords)*, `iris_drag(start_x, start_y, end_x, end_y)`, `iris_scroll(delta_y, delta_x=0)`, `iris_type_text(text, paste=False)`, `iris_press(keys)`, `iris_hold_key(key, duration_s=0.5)`, `iris_wait(seconds)`
  - App / Game Lifecycle (Windows): `iris_launch_app(target, args=None)`, `iris_focus_window(title_substring)`, `iris_process_alive(process_name)`, `iris_close_app(process_name, force=False)`
- **Tier B — Local Grounder Tools** (requires `grounder_configured=True` and a running Grounder server such as `iris serve-molmo` or OpenAI-compatible server):
  - `iris_ground(target)` and passing natural-language `target="..."` to `iris_click`, `iris_type_text`, `iris_scroll`, `iris_drag`.
- **Tier C — Vision Model Tools** (requires `vision_configured=True`, i.e., `IRIS_VISION_MODEL` + provider API key):
  - `iris_see(condition)`, `iris_expect(condition)`, `iris_wait_for(condition, timeout_s=10.0)`, `iris_extract(prompt, fields={"answer": "int"})`, `iris_act(goal, max_steps=15, expect=None, output_fields=None, dry_run=None)`

### Recommended Agent Loop (When YOU Are Already a Multimodal Agent)
1. Call `iris_display_info()` once to check driver and capabilities.
2. Call `iris_screenshot()` to see the current screen.
3. Act deterministically:
   - If `grounder_configured=True`: pass descriptive `target="..."` to `iris_click` / `iris_type_text` (pixel-accurate local grounding, zero extra cloud tokens).
   - If `grounder_configured=False`: estimate normalized `[0.0, 1.0]` `(x, y)` from the screenshot and call `iris_click(x=..., y=...)` directly — **do NOT fail or try to launch an 8B GPU server just to click**.
4. Re-capture `iris_screenshot()` after state transitions (app launch, navigation, submit) to verify the result yourself, or delegate multi-step sub-goals to `iris_act(goal, expect=..., output_fields=...)` when `vision_configured=True`.

## 3. CLI Fallback Workflow (Always Use `--json`)

```bash
# 1. Preflight check (Windows or Android)
uv run iris doctor --json
uv run iris doctor --driver android --adb-port 5038 --json

# 2. Capture screenshot to inspect
uv run iris screenshot --out .iris_traces/screen.png --json

# 3. Ground & interact
uv run iris ground "the red SUBMIT button in the center dialog" --json
uv run iris click "the red SUBMIT button" --verify-change --json
uv run iris click "report.pdf" --right --dry-run --json
uv run iris type "你好，Iris！" --target "Search input box"
uv run iris press "ctrl+s"
uv run iris scroll -5 --target "main viewport"

# 4. Autonomous goal with visual assertion & structured extraction
#    Use key:type syntax (safe in PowerShell, cmd, bash, and zsh)
uv run iris act "calculate 5 + 5 and get the answer" --extract-fields answer:int --json
uv run iris act "Open Settings and enter Battery" --driver android --adb-port 5038 --no-grounder --expect "Battery page is visible" --json

# 5. Inspect recent traces
uv run iris trace list --json
```

## 4. Guardrails & Pitfalls to Avoid

- **Never click blindly**: Always inspect the screen via `iris_screenshot` (or `iris screenshot`) before estimating `(x, y)` coordinates.
- **Describe targets visually**: Include visible text, color, icon shape, and approximate screen area (e.g., `"green '=' button at bottom-right of Calculator"`).
- **Android scrolling**: ALWAYS use `iris_scroll` / `iris scroll` (`delta_y < 0` scrolls down, `delta_y > 0` scrolls up) instead of `drag` for lists/feeds so you do not trigger Android's bottom Home navigation gesture bar.
- **Cross-shell `--extract-fields`**: Always pass `key:type,key2:type2` (e.g., `--extract-fields answer:int,tags:list[str]`) instead of quoted JSON — Windows PowerShell strips double quotes inside single-quoted arguments.
- **Do not auto-start `iris serve-molmo`**: Starting the 8B local Grounder consumes 7–11 GB VRAM and blocks a terminal; only start it if the user explicitly asks.
- **Token & latency defaults**: `IRIS_VISION_THINKING_BUDGET=0` is already the default, and `iris_act` supports multi-action batching + 4K grid diff automatically. Use `--thinking-budget 1024` only for unusually hard reasoning tasks.
- **Safety & human override**:
  - Pass `dry_run=True` / `--dry-run` to preview Plan + Ground + Trace without injecting real input.
  - On Windows, moving the mouse to `(0, 0)`, moving the mouse manually between steps, or pressing `Esc` immediately aborts `iris_act`.
  - Never execute destructive, account-modifying, or financial actions without explicit user confirmation.

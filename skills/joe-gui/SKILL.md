---
name: joe-gui
description: Operate Windows desktop apps, DirectX/Vulkan games, and Android ADB devices via pure-vision GUI grounding, input execution, and visual QA assertions using the Joe MCP Server or CLI. Use when an AI agent needs to observe a live screen, click/type/scroll non-DOM desktop or mobile UI, launch or smoke-test apps/games, or run autonomous visual tasks.
---

# Joe Pure-Vision GUI & Mobile Automation

Use **Joe** as your local-first **Visual Hand-Eye & QA Executor** while you act as the high-level Planner & Verifier.

> Need installation, MCP registration (Claude Code / Antigravity / Cursor), or troubleshooting? Read [`references/setup.md`](references/setup.md).

## 1. Choose the Right Execution Path

1. **MCP Server attached (STRONGLY PREFERRED — check BOTH eager AND lazy MCP servers!)**:
   - Look for `joe_*` in your direct tool list **OR** under a lazy-loaded MCP server named `joe` (e.g., invoked via `call_mcp_tool(ServerName="joe", ToolName="joe_display_info", Arguments={})`).
   - **NEVER fall back to CLI if an `joe` MCP server is available** (eager or lazy): MCP avoids repeated `uv run` startup overhead, avoids shell sandbox prompts, and returns screenshots directly without temp files.
   - Call `joe_display_info()` **once** first. It reports active driver (`WindowsDriver` / `AndroidDriver`), resolution, `dry_run`, `grounder_configured`, **`grounder_healthy`** (live `/health` probe), and `vision_configured`.
   - **Important**: `joe mcp` does **NOT** auto-start the local MolmoPoint GPU server (it stays a separate shared HTTP daemon on `127.0.0.1:8000` so MCP restarts don't time out or double-allocate VRAM).
2. **CLI fallback (ONLY when no `joe` MCP server exists at all)**: Run `joe` commands with `--json` so output is strict, spinner-free JSON.
   - Inside the Joe repo: `uv run joe ... --json`
   - From any other workspace: `uv run --directory <JOE_REPO> joe ... --json` (or `joe ... --json` if globally installed via `uv tool install`).

## 2. MCP Tool Tiers (Know What Needs Zero API Keys)

- **Tier A — Zero-API / Zero-VRAM Local Tools** (always work locally; no Grounder or Vision API key needed):
  - Observe & Info: `joe_display_info`, `joe_screenshot(max_size=1280, quality=85, window_title=None)` *(pass `window_title` on Windows to crop tightly to a specific window for crisp reading)*
  - Direct Input: `joe_click(x=..., y=..., button="left"|"right", clicks=1|2)` *(normalized `[0.0, 1.0]` coords)*, `joe_drag(start_x, start_y, end_x, end_y)`, `joe_scroll(delta_y, delta_x=0)`, `joe_type_text(text, paste=False, clear=False, press_enter=False)`, `joe_press(keys)`, `joe_hold_key(key, duration_s=0.5)`, `joe_wait(seconds)`, `joe_batch(actions=[...])` *(execute multiple sequential actions in ONE MCP call)*
  - App / Game Lifecycle (Windows): `joe_launch_app(target, args=None)`, `joe_focus_window(title_substring)`, `joe_process_alive(process_name)`, `joe_close_app(process_name, force=False)`
- **Tier B — Local Grounder Tools** (requires `grounder_configured=True` and a running Grounder server such as `joe serve-molmo` or OpenAI-compatible server):
  - `joe_ground(target)` and passing natural-language `target="..."` to `joe_click`, `joe_type_text`, `joe_scroll`, `joe_drag`.
- **Tier C — Vision Model Tools** (requires `vision_configured=True`, i.e., `JOE_VISION_MODEL` + provider API key):
  - `joe_see(condition)`, `joe_expect(condition)`, `joe_wait_for(condition, timeout_s=10.0)`, `joe_extract(prompt, fields={"answer": "int"})`, `joe_act(goal, max_steps=15, expect=None, output_fields=None, dry_run=None)`

### Recommended Agent Loop (When YOU Are Already a Multimodal Agent)
1. Call `joe_display_info()` once to check driver and live capabilities.
2. **Prefer the dedicated MolmoPoint Grounder (recommended default)** — UI tasks are typically single-path and general VLM coordinate guesses miss dense/small controls:
   - If `grounder_healthy=True`: pass descriptive `target="..."` to `joe_click` / `joe_type_text` (pixel-accurate local grounding, zero extra cloud tokens).
   - If `grounder_configured=True` and `grounder_healthy=False`: MolmoPoint is not running yet. Tell the user and offer to start it (or give them the command for their GPU profile from [`references/setup.md`](references/setup.md)):
     - 16 GB+ GPU (default, fastest): `uv run joe serve-molmo -P turbo` (~11.4 GB VRAM, ~244 ms warm)
     - 8–12 GB GPU (low VRAM): `uv run joe serve-molmo -P balanced` (~7.3 GB VRAM)
     - Linux/WSL2 FP8: `uv run joe serve-molmo -P fp8` (~10.3 GB VRAM, highest precision)
   - **Fallback only** (when no GPU grounder is available or `grounder_configured=False`): take `joe_screenshot()`, estimate normalized `[0.0, 1.0]` `(x, y)`, and call `joe_click(x=..., y=...)` directly (expect lower reliability on dense UIs).
3. Call `joe_screenshot()` before acting and after key state transitions (app launch, navigation, submit) to verify, or delegate multi-step sub-goals to `joe_act(goal, expect=..., output_fields=...)` when `vision_configured=True`.

## 3. CLI Fallback Workflow (Always Use `--json`)

```bash
# 1. Preflight check (Windows or Android)
uv run joe doctor --json
uv run joe doctor --driver android --adb-port 5038 --json

# 2. Capture screenshot to inspect
uv run joe screenshot --out .joe_traces/screen.png --json

# 3. Ground & interact
uv run joe ground "the red SUBMIT button in the center dialog" --json
uv run joe click "the red SUBMIT button" --verify-change --json
uv run joe click "report.pdf" --right --dry-run --json
uv run joe type "你好，Joe！" --target "Search input box" --clear --enter --json
uv run joe press "ctrl+s"
uv run joe scroll -5 --target "main viewport"

# 4. Autonomous goal with visual assertion & structured extraction
#    Use key:type syntax (safe in PowerShell, cmd, bash, and zsh)
uv run joe act "calculate 5 + 5 and get the answer" --extract-fields answer:int --json
uv run joe act "Open Settings and enter Battery" --driver android --adb-port 5038 --expect "Battery page is visible" --json

# 5. Inspect recent traces
uv run joe trace list --json
```

## 4. Guardrails & Pitfalls to Avoid

- **Never click blindly**: Always inspect the screen via `joe_screenshot` (or `joe screenshot`) before estimating `(x, y)` coordinates.
- **Describe targets visually**: Include visible text, color, icon shape, and approximate screen area (e.g., `"green '=' button at bottom-right of Calculator"`).
- **Android scrolling**: ALWAYS use `joe_scroll` / `joe scroll` (`delta_y < 0` scrolls down, `delta_y > 0` scrolls up) instead of `drag` for lists/feeds so you do not trigger Android's bottom Home navigation gesture bar.
- **Cross-shell `--extract-fields`**: Always pass `key:type,key2:type2` (e.g., `--extract-fields answer:int,tags:list[str]`) instead of quoted JSON — Windows PowerShell strips double quotes inside single-quoted arguments.
- **Starting `joe serve-molmo`**: MolmoPoint uses 7–11 GB VRAM and runs as a long-lived background HTTP server (`http://127.0.0.1:8000`). Confirm with the user (or follow their explicit request) before launching it as a background process, and verify readiness via `GET http://127.0.0.1:8000/health` or `joe_display_info()`.
- **Token & latency defaults**: `JOE_VISION_THINKING_BUDGET=0` is already the default, and `joe_act` supports multi-action batching + 4K grid diff automatically. Use `--thinking-budget 1024` only for unusually hard reasoning tasks.
- **Safety & human override**:
  - Pass `dry_run=True` / `--dry-run` to preview Plan + Ground + Trace without injecting real input.
  - On Windows, moving the mouse to `(0, 0)`, moving the mouse manually between steps, or pressing `Esc` immediately aborts `joe_act`.
  - Never execute destructive, account-modifying, or financial actions without explicit user confirmation.

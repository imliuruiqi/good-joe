# Security Policy

## Scope & Threat Model

Iris directly captures screen pixels and injects real OS-level mouse, keyboard, and touch events (Windows `SendInput`, Android ADB). Because GUI automation operates with the privileges of the current desktop session, please review the built-in safety boundaries before running autonomous agents.

## Built-In Safety Guardrails

1. **Dry-Run Simulation Mode (`dry_run=True` / `IRIS_DRY_RUN=true` / `--dry-run`)**
   - Runs screen capture, Vision planning, Grounding, and Trace generation **without** injecting any mouse, keyboard, or ADB input. Always use dry-run first when testing new prompts or untrusted workflows.
2. **Immediate Human Interrupts (Windows)**
   - **Fail-Safe Corner**: Moving the mouse cursor to the top-left corner (`<= 8 px`) raises `FailSafeTriggeredError` and halts execution.
   - **Global `Esc` Abort**: Pressing `Esc` raises `HumanInterruptError`.
   - **Human Mouse Takeover Detection**: Moving the mouse manually beyond the takeover threshold (`80 px` by default) raises `HumanInterruptError`.
3. **Privilege / UAC Boundaries (Windows UIPI)**
   - Iris respects Windows User Interface Privilege Isolation (UIPI) and will **not** silently bypass UAC prompts or inject input into elevated/administrator windows from a non-elevated process (`IRIS_DRIVER__CHECK_ELEVATED_WINDOW=true` by default).
4. **Confirmation Hooks (`ConfirmationHook`)**
   - Inject a custom `ConfirmationHook` to require explicit human approval before high-risk actions (e.g., purchases, deletions, credential entry).
5. **Local-First Privacy**
   - Never commit `.env`, `.iris_cache/`, `.iris_experience/`, or `.iris_traces/` (all ignored in `.gitignore`).
   - Trace screenshots and visual patch caches stay strictly on local disk. When using a cloud `VisionProvider`, only the frames sent for planning/verification leave your machine; local Grounders (`MolmoPoint-GUI-8B` / local `llama-server` / `Ollama`) keep all grounding traffic on `127.0.0.1`.

## Reporting a Vulnerability

If you discover a security vulnerability (for example: command injection in ADB/process helpers, arbitrary file access in Trace Viewer or MCP tools, or guardrail bypasses), please **do not** open a public GitHub Issue.

Instead, report it privately via **GitHub Security Advisories** ("Report a vulnerability" under the repository's **Security** tab) with:
- A clear description of the issue and affected component
- Minimal reproduction steps or proof-of-concept
- Expected vs. actual behavior

We will acknowledge receipt within 72 hours and coordinate a fix before public disclosure.

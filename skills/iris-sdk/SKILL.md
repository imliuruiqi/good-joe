---
name: iris-sdk
description: Write clean, idiomatic Python automation scripts and pytest visual QA suites using the `iris` library (`import iris`). Use when a developer or AI coding agent wants to author reusable desktop/game/Android automation code, pytest suites, CI/CD visual tests, or offline unit tests with `iris.testing`.
---

# Writing Python Automation & Pytest Suites with the Iris SDK

Use this skill when **writing Python code** (`import iris`) for automation scripts, visual QA tests, and CI/CD pipelines. (If you want to operate the live desktop yourself via MCP tools, use the `iris-gui` skill instead.)

## 1. Choose One of Two Clean Entry Points

1. **One-shot stateless script** (auto-loads `.env` / `IRIS_*`, no setup needed):
   ```python
   import iris

   iris.act("Open Calculator and compute 256 * 128").expect("Display shows 32,768")
   ```
2. **Managed stateful `agent`** (full memory, isolated Trace report, auto-cleanup; `Iris` and `Agent` are aliases):
   ```python
   from iris import Iris

   with Iris(run_name="invoice_sync") as agent:
       agent.act("Copy total from Calculator into Notepad").expect("Notepad shows the total")
   ```
3. **Pytest suite** (built-in `pytest11` plugin provides `agent` fixture — no `conftest.py` needed):
   ```python
   def test_calculator(agent):
       with agent.app("calc.exe", process="CalculatorApp.exe", title="Calculator"):
           agent.type("256*128", enter=True).expect("Display shows 32,768")
   ```

## 2. Core API & When to Use `act()` vs Primitives

- **Default to `agent.act(goal, expect=..., output_schema=...)`**: Most robust, self-healing, supports multi-action batching, works seamlessly across multiple apps without needing `agent.app()`.
- **Use deterministic primitives** (`click`, `type`, `press`, `hold_key`, `scroll`, `drag`) when you need **$0 cloud token cost**, millisecond speed, or strict deterministic control (e.g., game input or known form fields).
- **Attach visual assertions directly**:
  - `agent.act("...").expect("condition")`
  - `agent.click("Submit").expect("Success toast visible")`
  - `agent.type("hello", target="Search", clear=True, enter=True).expect("Results visible")`
- **Structured extraction**: Pass a Pydantic v2 `BaseModel` to `agent.extract(prompt, schema=MyModel)` or `agent.act(goal, output_schema=MyModel)`.
- **Optional single-app lifecycle**: Wrap with `with agent.app("app.exe", process="App.exe", title="Title"):` only when you want auto-launch, ready-wait, and guaranteed process cleanup. For cross-app desktop flows, omit `agent.app()`.

## 3. Running in Pytest & CI/CD

```bash
uv run pytest tests/qa/ --iris-trace=retain-on-failure   # default: keeps failed traces + suite_report.html
uv run pytest tests/qa/ --iris-trace=on                  # keep all traces locally
uv run pytest tests/qa/ --iris-dry-run                   # simulate without injecting input
uv run pytest tests/qa/ --iris-driver=android --iris-adb-port=5038 --iris-no-grounder
```

## 4. Writing Fast Offline Unit Tests for User Automation Code

Never require a real desktop/GPU to unit-test business logic in CI — use `iris.testing.fake_agent`:

```python
from iris.testing import fake_agent

def test_my_workflow():
    with fake_agent(see=[True], extract=[{"answer": 10}]) as agent:
        agent.click("Equals").expect("Answer is 10")
```

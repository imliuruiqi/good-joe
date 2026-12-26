# Iris Python SDK & Pytest CI/CD Guide

Write concise, pure-vision GUI automation scripts and pytest suites for **Windows Desktop**, **DirectX/Vulkan Games**, and **Android ADB** — with zero DOM/XPath selectors and built-in HTML trace reports.

---

## 1. Two Usage Modes (`httpx.get` vs `with httpx.Client()`)

| Mode | Entry Point | State & Memory | Lifecycle & Trace | Best For |
|---|---|---|---|---|
| **One-Shot (Stateless)** | `iris.act(...)`, `iris.click(...)` | Fresh per `act()` (no history) | Shared default session (auto-loads `.env`) | 2-line quick scripts & ad-hoc checks |
| **Managed Agent (Stateful)** | `with Iris(run_name=...) as agent:` (or `iris.Agent`) / pytest `def test_x(agent):` | Full `SlidingWindowMemory` shared across steps | Isolated Trace folder, auto-closes DXGI/HTTP/Trace | Multi-step scripts, cross-app workflows, pytest & CI/CD |

### Mode 1 — 2-Line One-Shot Script
```python
import iris

iris.act("Open Calculator and compute 256 * 128").expect("Display shows 32,768")
```

### Mode 2 — Managed Stateful Agent
```python
from pydantic import BaseModel
from iris import Iris

class CalcAnswer(BaseModel):
    answer: int

with Iris(run_name="calc_check") as agent:
    res = agent.act(
        "Compute 256 * 128 in Calculator",
        output_schema=CalcAnswer,
    ).expect("Calculator displays 32,768")
    print(res.output.answer)  # 32768
```

---

## 2. Choosing `agent.act()` vs Low-Level Primitives

Iris operates on the **entire active desktop or phone screen** by default (cross-app workflows work out of the box without wrapping an `.exe`).

| API | When to Use | Strengths | Cost & Speed |
|---|---|---|---|
| **`agent.act(...)`** *(default recommendation)* | Cross-app workflows, complex navigation, dynamic/changing UI, game menus | Self-healing reflection, multi-action batching, ExperienceMemory | Uses Vision LLM tokens (~2–6s/turn) |
| **`click` / `type` / `press` / `hold_key` / `scroll`** | Fixed repetitive forms, tight game input, deterministic checkpoints | **Zero cloud LLM tokens**, millisecond speed (~20ms cache hit), exact control | **$0 cloud cost** |
| **Hybrid (Best Practice)** | Use `act()` for adaptive navigation + `type(..., clear=True, enter=True)` / `.expect(...)` for deterministic inputs & assertions | Best balance of robustness and speed | Minimal token spend |

### Context-Aware Chained Assertions (`.expect(...)`)
Every action and `act()` returns its structured result (`ActionResult` / `TaskResult`) with fluent `.expect(condition)` support:

```python
agent.act("Copy total from Calculator and paste into Notepad").expect("Notepad shows the total")
agent.click("Submit button").expect("Green confirmation banner is visible")
agent.type("256*128", clear=True, enter=True).expect("Display shows 32,768")
```

### Optional App Lifecycle (`with agent.app(...):`)
Only needed when a test wants isolated launch, window-ready polling, and guaranteed cleanup on exit/failure:

```python
with agent.app("calc.exe", process="CalculatorApp.exe", title="Calculator"):
    agent.type("256*128", enter=True).expect("Display shows 32,768")
```

---

## 3. Built-in `pytest` Plugin & CI/CD Reports

Iris automatically registers a `pytest11` plugin. No `conftest.py` boilerplate is needed:

```python
def test_calculator_smoke(agent):
    with agent.app("calc.exe", process="CalculatorApp.exe", title="Calculator"):
        agent.type("256*128", enter=True).expect("Display shows 32,768")
```

Run with CI-friendly flags:

```bash
# Keep traces only for failed tests (Playwright-style, default)
uv run pytest tests/qa/ --iris-trace=retain-on-failure

# Keep all traces (useful for local debugging)
uv run pytest tests/qa/ --iris-trace=on

# Dry-run without injecting real mouse/keyboard input
uv run pytest tests/qa/ --iris-dry-run

# Android ADB target
uv run pytest tests/qa/ --iris-driver=android --iris-adb-port=5038 --iris-no-grounder
```

What the plugin does automatically:
1. Gives each test an isolated trace run under `.iris_traces/suite_<timestamp>/`.
2. On test failure, captures a final **failure screenshot** into that test's Material Design 3 Trace Viewer (`report.html`).
3. Generates a suite-level **`suite_report.html`** linking to every retained test trace.
4. On GitHub Actions (`GITHUB_STEP_SUMMARY` set), appends a Markdown Pass/Fail/Steps/Tokens summary table automatically.

---

## 4. Headless CI Unit Testing (`iris.testing`)

Test your own Iris automation helper functions in headless Linux CI (0 GPU, 0 API keys, <0.1s) using `fake_agent`:

```python
from iris.testing import fake_agent

def test_my_flow_logic():
    with fake_agent(see=[True], extract=[{"answer": 42}]) as agent:
        agent.click("Calculate button").expect("Result is shown")
        assert len(agent.history) == 2
```

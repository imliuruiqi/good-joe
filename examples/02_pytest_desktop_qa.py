"""Example 2: Pytest desktop QA suite using Iris's built-in `agent` fixture.

Run locally or in CI:
    uv run pytest examples/02_pytest_desktop_qa.py --iris-trace=on
"""

from __future__ import annotations

import pytest

from iris import Agent

pytestmark = pytest.mark.integration


def test_calculator_expressions(agent: Agent) -> None:
    with agent.app("calc.exe", process="CalculatorApp.exe", title="Calculator"):
        agent.type("256*128", enter=True).expect("Calculator displays 32,768")
        agent.type("1024/16", enter=True).expect("Calculator displays 64")


def test_cross_app_notepad_input(agent: Agent) -> None:
    with agent.app("notepad.exe", process="Notepad.exe", title="Notepad"):
        agent.type("第一行：Hello Iris!", clear=True, enter=True)
        agent.type("Second line: 中文输入验证 2026").expect("Two lines of text are visible")

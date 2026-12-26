"""Example 3: DirectX/Vulkan game smoke test combining `agent.app()` and `agent.act()`.

Run:
    uv run pytest examples/03_game_smoke_test.py --iris-trace=retain-on-failure
"""

from __future__ import annotations

import pytest

from iris import Agent

pytestmark = pytest.mark.integration


def test_game_main_menu_smoke(agent: Agent) -> None:
    # Replace target/process with any locally installed game or Steam .url shortcut.
    with agent.app("Overcooked! 2.url", process="Overcooked2.exe", timeout_s=20.0):
        agent.wait_for("Game title screen or main menu is visible", timeout_s=20.0)
        agent.press("space")
        agent.act(
            "Open the Settings menu, verify options are visible, then return to the main menu",
            expect="Main menu is visible again",
            max_steps=6,
        )

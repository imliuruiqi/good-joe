"""Example 4: Headless CI unit test for custom Iris automation workflows (0 GPU, 0 API key).

Run anywhere (including Linux CI):
    uv run pytest examples/04_ci_headless_mock.py
"""

from __future__ import annotations

from pydantic import BaseModel

from iris import Agent, PlannedAction
from iris.testing import fake_agent


class OrderSummary(BaseModel):
    order_id: str
    total: float


def run_checkout_workflow(agent: Agent) -> OrderSummary:
    agent.click("Checkout button").expect("Checkout modal is visible")
    res = agent.act(
        "Complete the checkout form and confirm the order",
        output_schema=OrderSummary,
    ).expect("Order confirmation banner is visible")
    assert isinstance(res.output, OrderSummary)
    return res.output


def test_checkout_workflow_offline() -> None:
    with fake_agent(
        see=[True, True],
        plans=[PlannedAction(action="finish", reasoning="Order placed", final_answer="ORD-42")],
        extract=[{"order_id": "ORD-42", "total": 99.5}],
    ) as agent:
        summary = run_checkout_workflow(agent)
        assert summary.order_id == "ORD-42"
        assert summary.total == 99.5

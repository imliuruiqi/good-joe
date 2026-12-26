"""Example 1: Concise desktop automation script with `iris.Agent()` and `.expect()`."""

from __future__ import annotations

from pydantic import BaseModel

import iris


class CalcResult(BaseModel):
    answer: int


def main() -> None:
    with (
        iris.Agent(run_name="example_quick_calc") as agent,
        agent.app("calc.exe", process="CalculatorApp.exe", title="Calculator"),
    ):
        agent.type("256*128", enter=True).expect("Calculator displays 32,768")
        result = agent.extract("Read the main displayed number", schema=CalcResult)
        print(f"Answer: {result.answer}")


if __name__ == "__main__":
    main()

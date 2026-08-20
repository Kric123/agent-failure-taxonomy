"""Two agents with the same pass rate and completely different problems.

Run:  python examples/profile_demo.py

The point of the taxonomy: a success rate cannot distinguish these two, and they
need opposite fixes.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentfail import FailureMix, profile, simulate  # noqa: E402

SCENARIOS = [
    (
        "Agent A -- confused about the task",
        FailureMix(planning=0.24, tool_selection=0.12, execution=0.02, recovery=0.02),
    ),
    (
        "Agent B -- understands the task, ignores errors",
        FailureMix(planning=0.02, tool_selection=0.02, execution=0.06, recovery=0.30),
    ),
]


def main() -> None:
    for name, mix in SCENARIOS:
        traces = [lt.trace for lt in simulate(mix, n_traces=1000, seed=11)]
        print(f"\n{name}")
        print(profile(traces).summary())

    print()
    print("=" * 62)
    print(
        "Both agents fail about 40% of the time. A pass rate says they are\n"
        "equally good and gives no way to choose what to work on.\n\n"
        "A is failing before it acts: it does not know what the task needs.\n"
        "Rewriting the tool descriptions would help it and do nothing for B.\n\n"
        "B knows exactly what to do and gives up the moment a call errors.\n"
        "Surfacing errors in the loop would help it and do nothing for A."
    )
    print("=" * 62)


if __name__ == "__main__":
    main()

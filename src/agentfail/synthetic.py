"""Agent runs whose true failure stage is known by construction.

A classifier that assigns labels nobody can check is only moving the problem.
These generators produce traces where the cause of failure is fixed in advance,
so :func:`agentfail.classify.classify` can be scored against ground truth rather
than against intuition.

The same idea drives the test suite: inject a known mix of failure modes, then
check the recovered distribution matches what went in.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .trace import Stage, Step, Task, Trace

__all__ = ["LabelledTrace", "FailureMix", "simulate", "DEFAULT_TASK"]

DEFAULT_TASK = Task(
    name="lookup_and_book",
    required_tools=frozenset({"search", "book"}),
    available_tools=frozenset({"search", "book", "weather", "calendar"}),
)


@dataclass(frozen=True)
class LabelledTrace:
    """A trace paired with the stage that was deliberately broken."""

    trace: Trace
    true_stage: Stage


@dataclass(frozen=True)
class FailureMix:
    """How often each failure mode is injected. The remainder succeeds."""

    planning: float = 0.0
    tool_selection: float = 0.0
    execution: float = 0.0
    recovery: float = 0.0

    def __post_init__(self) -> None:
        total = self.planning + self.tool_selection + self.execution + self.recovery
        if total > 1.0 + 1e-9:
            raise ValueError(f"failure rates sum to {total:.3f}; cannot exceed 1.0")
        for name, v in vars(self).items():
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")

    @property
    def success_rate(self) -> float:
        return 1.0 - (self.planning + self.tool_selection + self.execution + self.recovery)


def _success(task: Task) -> Trace:
    return Trace(task, tuple(Step(t) for t in sorted(task.required_tools)), True)


def _planning_failure(task: Task, rng: np.random.Generator) -> Trace:
    """Stops without ever attempting one of the required tools, and no error."""
    required = sorted(task.required_tools)
    dropped = required[int(rng.integers(len(required)))]
    kept = [t for t in required if t != dropped]
    return Trace(task, tuple(Step(t) for t in kept), False)


def _tool_selection_failure(task: Task, rng: np.random.Generator) -> Trace:
    """Invents a tool the task never offered."""
    steps = [Step(t) for t in sorted(task.required_tools)]
    insert_at = int(rng.integers(len(steps) + 1))
    steps.insert(insert_at, Step("nonexistent_tool"))
    return Trace(task, tuple(steps), False)


def _execution_failure(task: Task, rng: np.random.Generator) -> Trace:
    """A call errors, the agent tries something different, and it still fails."""
    required = sorted(task.required_tools)
    broken = required[int(rng.integers(len(required)))]
    others = sorted(task.available_tools - {broken})
    fallback = others[int(rng.integers(len(others)))]
    return Trace(
        task,
        (
            Step(broken, {"attempt": 1}, ok=False, error="upstream 503"),
            Step(fallback),
            Step(broken, {"attempt": 2}, ok=False, error="upstream 503"),
        ),
        False,
    )


def _recovery_failure(task: Task, rng: np.random.Generator) -> Trace:
    """A call errors and the agent stops, or repeats the identical call."""
    required = sorted(task.required_tools)
    broken = required[int(rng.integers(len(required)))]
    failed = Step(broken, {"attempt": 1}, ok=False, error="rate limited")
    if rng.random() < 0.5:
        return Trace(task, (failed,), False)  # gave up
    return Trace(task, (failed, failed), False)  # retried identically


def simulate(
    mix: FailureMix,
    n_traces: int = 500,
    task: Task | None = None,
    seed: int = 0,
) -> list[LabelledTrace]:
    """Generate labelled traces according to ``mix``.

    Args:
        mix: how often to inject each failure mode.
        n_traces: how many runs to produce.
        task: the task to run against. Defaults to a two-tool booking task.
        seed: for reproducibility.

    Returns:
        Traces paired with the stage deliberately broken in each.
    """
    if n_traces < 1:
        raise ValueError("n_traces must be >= 1")
    task = task or DEFAULT_TASK
    rng = np.random.default_rng(seed)

    thresholds = [
        (mix.planning, Stage.PLANNING, _planning_failure),
        (mix.tool_selection, Stage.TOOL_SELECTION, _tool_selection_failure),
        (mix.execution, Stage.EXECUTION, _execution_failure),
        (mix.recovery, Stage.RECOVERY, _recovery_failure),
    ]

    out: list[LabelledTrace] = []
    for _ in range(n_traces):
        u = rng.random()
        cumulative = 0.0
        chosen: LabelledTrace | None = None
        for rate, stage, build in thresholds:
            cumulative += rate
            if u < cumulative:
                chosen = LabelledTrace(build(task, rng), stage)
                break
        out.append(chosen or LabelledTrace(_success(task), Stage.NONE))
    return out

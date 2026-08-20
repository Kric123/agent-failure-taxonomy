"""The trace format: what an agent did, step by step.

Any agent framework can be audited by this library as long as its run can be
expressed as a sequence of steps. The schema is deliberately small -- what the
agent intended, which tool it called, what came back, and whether that call
errored -- because anything richer would tie the analysis to one framework.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

__all__ = ["Stage", "Step", "Trace", "Task"]


class Stage(str, Enum):
    """Where in the agent loop a failure originated.

    The four are ordered by how early they occur. When several could apply, the
    earliest wins: an agent that never formed a viable plan did not really fail
    at execution, even though the execution is what visibly broke.
    """

    PLANNING = "planning"
    TOOL_SELECTION = "tool_selection"
    EXECUTION = "execution"
    RECOVERY = "recovery"
    NONE = "none"

    @property
    def order(self) -> int:
        return {
            Stage.PLANNING: 0,
            Stage.TOOL_SELECTION: 1,
            Stage.EXECUTION: 2,
            Stage.RECOVERY: 3,
            Stage.NONE: 4,
        }[self]


@dataclass(frozen=True)
class Step:
    """One tool call in an agent run."""

    tool: str
    args: dict = field(default_factory=dict)
    ok: bool = True
    error: str | None = None

    def __post_init__(self) -> None:
        if self.ok and self.error is not None:
            raise ValueError("a successful step cannot carry an error")
        if not self.ok and self.error is None:
            raise ValueError("a failed step must say what went wrong")


@dataclass(frozen=True)
class Task:
    """What the agent was asked to do, and what a correct run looks like.

    ``required_tools`` is the set of tools any correct solution must call.
    ``valid_plans`` optionally lists acceptable orderings; when empty, any
    ordering containing the required tools counts as a viable plan.
    """

    name: str
    required_tools: frozenset[str]
    available_tools: frozenset[str]
    valid_plans: tuple[tuple[str, ...], ...] = ()

    def __post_init__(self) -> None:
        missing = self.required_tools - self.available_tools
        if missing:
            raise ValueError(f"task requires tools it cannot reach: {sorted(missing)}")


@dataclass(frozen=True)
class Trace:
    """A complete agent run against one task."""

    task: Task
    steps: tuple[Step, ...]
    succeeded: bool

    @property
    def tools_called(self) -> tuple[str, ...]:
        return tuple(s.tool for s in self.steps)

    @property
    def had_error(self) -> bool:
        return any(not s.ok for s in self.steps)

    @property
    def first_error_index(self) -> int | None:
        for i, s in enumerate(self.steps):
            if not s.ok:
                return i
        return None

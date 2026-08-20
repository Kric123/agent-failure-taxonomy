"""Where a fleet of agent runs breaks, and what to do about it.

A pass rate says how often the agent works. This says which stage to fix first,
which is the only question a pass rate cannot answer.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from .classify import classify
from .trace import Stage, Trace

__all__ = ["FailureProfile", "profile", "REMEDIES"]

REMEDIES: dict[Stage, str] = {
    Stage.PLANNING: "the agent does not know what the task requires: fix the prompt, "
    "the tool descriptions, or the task decomposition",
    Stage.TOOL_SELECTION: "the agent picks the wrong instrument: tighten tool names and "
    "descriptions, or constrain the callable set",
    Stage.EXECUTION: "tools fail under the agent rather than because of it: fix the tools, "
    "the argument schema, or add retries with backoff",
    Stage.RECOVERY: "the agent is told something went wrong and ignores it: surface errors "
    "in the loop and require an explicit next action",
}


@dataclass(frozen=True)
class FailureProfile:
    """Distribution of failure stages across a set of runs."""

    n_traces: int
    counts: dict[Stage, int]

    @property
    def success_rate(self) -> float:
        return self.counts.get(Stage.NONE, 0) / self.n_traces

    @property
    def n_failures(self) -> int:
        return self.n_traces - self.counts.get(Stage.NONE, 0)

    def share(self, stage: Stage) -> float:
        """Share of *failures* attributed to a stage, not share of all runs."""
        if self.n_failures == 0:
            return 0.0
        return self.counts.get(stage, 0) / self.n_failures

    @property
    def dominant(self) -> Stage | None:
        """The stage responsible for the most failures, if any run failed."""
        failures = {s: c for s, c in self.counts.items() if s is not Stage.NONE and c}
        return max(failures, key=failures.__getitem__) if failures else None

    def summary(self) -> str:
        lines = [
            "Agent failure profile",
            "=" * 62,
            f"  runs {self.n_traces}   success {self.success_rate:.1%}   "
            f"failures {self.n_failures}",
            "-" * 62,
        ]
        for stage in (Stage.PLANNING, Stage.TOOL_SELECTION, Stage.EXECUTION, Stage.RECOVERY):
            count = self.counts.get(stage, 0)
            bar = "#" * round(self.share(stage) * 30)
            lines.append(f"  {stage.value:<15} {count:>5}  {self.share(stage):>6.1%}  {bar}")
        lines.append("-" * 62)
        if self.dominant is not None:
            lines.append(f"  Fix first: {self.dominant.value}")
            lines.append(f"    {REMEDIES[self.dominant]}")
        else:
            lines.append("  No failures in this set.")
        lines.append("=" * 62)
        return "\n".join(lines)


def profile(traces: Sequence[Trace]) -> FailureProfile:
    """Classify every run and count the stages.

    Args:
        traces: runs to analyse.

    Returns:
        A :class:`FailureProfile`. Shares are expressed against the number of
        *failures*, not the number of runs, so a fleet at 95% success still
        reports a meaningful breakdown of the remaining 5%.
    """
    if not traces:
        raise ValueError("need at least one trace")
    counts = Counter(classify(t) for t in traces)
    return FailureProfile(n_traces=len(traces), counts=dict(counts))

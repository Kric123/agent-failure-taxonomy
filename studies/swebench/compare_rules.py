"""Does "the agent adapted" mean the next step differed, or any later step?

Rule 3 versus rule 4 -- recovery versus execution -- is the distinction this repo
argues matters most. On synthetic traces it works, because those traces are short.
On 300 real SWE-agent runs with a median of 27 steps, recovery collapsed to 1.8%
and execution took 66.4%, because ``_adapted_after_error`` returns True if ANY
later step differs from the failed one, and on a long trace something always does.

So the current definition is partly measuring trace length. This script tests
three definitions of adaptation against a label neither of them can see:

    any      any later step differs          <- what the library does today
    next     the immediately following step differs
    window3  any of the next three steps differs

and scores each by how strongly the resulting stage attribution associates with
``exit_status``, which SWE-agent emits and none of these rules ever sees.

A caveat that has to travel with the number: stronger association is evidence
that a definition tracks something real, not proof that it is the right
definition. ``exit_status`` is a coarse label and agreeing with it harder is not
automatically better. It is, however, the only external signal available.

Usage:
    pip install datasets
    PYTHONPATH=src python studies/swebench/compare_rules.py
"""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from adapter import load_traces  # noqa: E402  -- sibling module
from agentfail import Stage, Trace, classify

N_ROWS = 1000

MODES = ("any", "next", "window3")


def adapted_after_error(trace: Trace, error_index: int, mode: str) -> bool:
    """Did the agent try something different after the step at ``error_index``?

    Repeating the identical call is never adaptation. The modes differ only in
    how long a window they are willing to look in.
    """
    after = trace.steps[error_index + 1 :]
    if not after:
        return False
    if mode == "next":
        after = after[:1]
    elif mode == "window3":
        after = after[:3]
    failed = trace.steps[error_index]
    return any(s.tool != failed.tool or s.args != failed.args for s in after)


def classify_variant(trace: Trace, mode: str) -> Stage:
    """The library's five rules, with the adaptation test swapped out.

    Mirrors ``agentfail.classify`` exactly apart from the adaptation call. The
    equivalence assertion in ``main`` is what keeps that claim honest -- if the
    library's rules change and this drifts, the run fails loudly instead of
    quietly comparing two different classifiers.
    """
    if trace.succeeded:
        return Stage.NONE

    called = set(trace.tools_called)
    if called - trace.task.available_tools:
        return Stage.TOOL_SELECTION

    error_index = trace.first_error_index
    if not trace.task.required_tools <= called and error_index is None:
        return Stage.PLANNING

    if error_index is not None:
        return (
            Stage.EXECUTION
            if adapted_after_error(trace, error_index, mode)
            else Stage.RECOVERY
        )
    return Stage.PLANNING


def cramers_v(table: np.ndarray) -> tuple[float, float]:
    """(Cramer's V, chi-square) for a contingency table.

    V is on [0, 1] and comparable across tables of different sizes, which is the
    reason for using it here rather than raw chi-square: the three modes produce
    tables of the same shape but very different cell counts.
    """
    n = table.sum()
    if n == 0:
        return float("nan"), float("nan")
    row = table.sum(axis=1, keepdims=True)
    col = table.sum(axis=0, keepdims=True)
    expected = row @ col / n
    mask = expected > 0
    chi2 = float((((table - expected) ** 2)[mask] / expected[mask]).sum())
    k = min(table.shape) - 1
    return (float(np.sqrt(chi2 / (n * k))) if k > 0 else float("nan")), chi2


def main() -> int:
    traces, statuses, dropped = load_traces(N_ROWS)
    print(f"Parsed {len(traces):,} trajectories ({dropped} dropped)\n")

    # The comparison is only meaningful if the reimplementation is faithful.
    mismatches = sum(classify_variant(t, "any") is not classify(t) for t in traces)
    assert mismatches == 0, f"variant disagrees with agentfail.classify on {mismatches} traces"
    print(f"  mode='any' reproduces agentfail.classify on all {len(traces):,} traces\n")

    stages = [s for s in Stage if s is not Stage.NONE]
    exit_values = sorted(set(statuses))

    # ------------------------------------------------------ profile per mode
    print("Failure share by adaptation definition")
    print("=" * 62)
    print(f"  {'':<10s}" + "".join(f"{s.value[:12]:>14s}" for s in stages))
    scores = {}
    tables = {}
    for mode in MODES:
        labels = [classify_variant(t, mode) for t in traces]
        failures = [s for s in labels if s is not Stage.NONE]
        counts = Counter(failures)
        cells = "".join(f"{counts[s] / len(failures):>13.1%} " for s in stages)
        print(f"  {mode:<10s}{cells}")

        grid: dict[str, Counter] = defaultdict(Counter)
        for stage, status in zip(labels, statuses):
            if stage is not Stage.NONE:
                grid[status][stage] += 1
        table = np.array(
            [[grid[status][stage] for stage in stages] for status in exit_values],
            dtype=float,
        )
        tables[mode] = (grid, table)
        scores[mode] = cramers_v(table)

    # ------------------------------------------- association with exit_status
    print("\n\nAssociation with exit_status (a label none of these rules can see)")
    print("=" * 68)
    print(f"  {'mode':<10s}{'Cramer V':>12s}{'chi-square':>14s}")
    for mode in MODES:
        v, chi2 = scores[mode]
        print(f"  {mode:<10s}{v:>12.3f}{chi2:>14.1f}")

    best = max(MODES, key=lambda m: scores[m][0])
    print(f"\n  Strongest association: '{best}'.")
    print("  Higher V means the stage attribution carries more information about")
    print("  how the run actually ended. It does NOT by itself prove the definition")
    print("  is correct -- exit_status is coarse, and agreeing with it harder is not")
    print("  automatically better.")

    # ------------------------------------------------ the winning cross-tab
    grid, _ = tables[best]
    print(f"\n\nStage vs exit_status under mode='{best}'")
    print("=" * 68)
    print(f"  {'exit_status':<26s}" + "".join(f"{s.value[:12]:>14s}" for s in stages) + f"{'n':>7s}")
    for status in sorted(grid, key=lambda k: -sum(grid[k].values())):
        counts = grid[status]
        n = sum(counts.values())
        cells = "".join(f"{counts[s] / n:>13.0%} " for s in stages)
        print(f"  {status:<26s}{cells}{n:>6,}")

    # -------------------------------------------------- trace-length control
    print("\n\nIs recovery just short traces? (median steps per assigned stage)")
    print("=" * 68)
    print(f"  {'mode':<10s}" + "".join(f"{s.value[:12]:>14s}" for s in stages))
    for mode in MODES:
        by_stage: dict[Stage, list[int]] = defaultdict(list)
        for trace in traces:
            stage = classify_variant(trace, mode)
            if stage is not Stage.NONE:
                by_stage[stage].append(len(trace.steps))
        cells = ""
        for stage in stages:
            values = sorted(by_stage[stage])
            cells += f"{(values[len(values) // 2] if values else 0):>13,} "
        print(f"  {mode:<10s}{cells}")
    print("\n  Under 'any', recovery should look much shorter than execution: that gap")
    print("  IS the length artefact. A definition that closes it is measuring")
    print("  behaviour instead of transcript length.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Turn real SWE-agent trajectories into ``Trace`` objects and profile them.

``verify_traces.py`` measured the format rather than assuming it. Three results
from that run determine everything here:

    the action is always a fenced code block   8,147 of 8,150 agent turns (100.0%)
    the agent's role is "ai", not "assistant"  (assuming otherwise sampled zero turns)
    the environment states outcomes explicitly  "Your command ran successfully",
                                                "Your proposed edit has introduced
                                                new syntax error(s)", "command not
                                                found", tracebacks

Two modelling decisions are forced by the data, and both are choices rather than
facts. They are stated here so they can be argued with:

1.  ``available_tools`` cannot be a whitelist. SWE-agent permits arbitrary bash
    alongside its own commands, so there is no closed set to check against.
    Instead the environment is treated as the authority: a command is
    unavailable exactly when the environment answered "command not found" or
    "is not a valid command". That is ground truth rather than a spec, and it is
    what makes rule 1 fire on real data.

2.  ``required_tools`` is not declared by SWE-bench. ``{edit, submit}`` is used:
    resolving a GitHub issue requires modifying a file and submitting a patch, so
    a run that never edits never formed an approach. This is the weakest link in
    the study and the honest place to attack it.

Usage:
    pip install datasets
    PYTHONPATH=src python studies/swebench/adapter.py
"""

from __future__ import annotations

import re
import sys
from collections import Counter, defaultdict

from agentfail import Stage, Step, Task, Trace, classify, profile

DATASET = "nebius/SWE-agent-trajectories"
N_ROWS = 300

AGENT_ROLES = {"ai", "assistant"}

# 100.0% hit rate measured in verify_traces.py section 6.
ACTION_BLOCK = re.compile(r"```(?:bash|sh)?\s*\n(.*?)\n?```", re.S)

# The environment declaring that a command does not exist. This is what makes a
# call a tool-selection failure, and it is the environment's judgement rather
# than ours.
UNAVAILABLE_MARKERS = (
    "command not found",
    "is not a valid command",
    "Unknown command",
)

# Failure markers. Most are checked against the OPENING LINE of the observation
# rather than the whole text: "Error:" appears in 19.3% of observations, but much
# of that is file content being displayed rather than a failure, and matching it
# anywhere would classify successful `open` calls as errors.
OPENING_LINE_FAILURES = (
    "Your proposed edit has introduced new syntax error",
    "Traceback (most recent call last)",
    "No executable found for",
    "usage: ",
)

ANYWHERE_FAILURES = UNAVAILABLE_MARKERS + (
    "No such file or directory",
    "SyntaxError:",
)

SUCCESS_MARKER = "Your command ran successfully"

REQUIRED = frozenset({"edit", "submit"})


def extract_command(text: str) -> str | None:
    """The command the agent issued, or None if this turn contained no action."""
    match = ACTION_BLOCK.search(text)
    if not match:
        return None
    body = match.group(1).strip()
    return body or None


def split_command(command: str) -> tuple[str, str]:
    """(tool name, remaining argument text). The tool is the first token."""
    first_line = command.split("\n", 1)[0].strip()
    parts = first_line.split(None, 1)
    if not parts:
        return "", ""
    return parts[0], (parts[1] if len(parts) > 1 else "")


def observation_failed(observation: str) -> str | None:
    """Return a short reason if the environment reported a failure, else None."""
    text = observation.strip()
    if not text:
        return None
    if text.startswith(SUCCESS_MARKER):
        return None

    opening = text.split("\n", 1)[0]
    for marker in OPENING_LINE_FAILURES:
        if marker in opening:
            return marker
    for marker in ANYWHERE_FAILURES:
        if marker in text:
            return marker
    return None


def parse_trace(row) -> tuple[Trace, str] | None:
    """Build a Trace from one trajectory. Returns (trace, exit_status).

    None means the run contained no parseable action at all, which should be
    rare; the count is reported so a parser regression is visible rather than
    quietly shrinking the sample.
    """
    messages = row["trajectory"]
    steps: list[Step] = []
    unavailable: set[str] = set()

    for i, message in enumerate(messages):
        if message["role"] not in AGENT_ROLES:
            continue
        command = extract_command(message["text"])
        if command is None:
            continue
        tool, args = split_command(command)
        if not tool:
            continue

        observation = messages[i + 1]["text"] if i + 1 < len(messages) else ""
        reason = observation_failed(observation)
        if reason in UNAVAILABLE_MARKERS:
            unavailable.add(tool)

        steps.append(
            Step(
                tool=tool,
                args={"raw": args},
                ok=reason is None,
                error=reason,
            )
        )

    if not steps:
        return None

    called = {s.tool for s in steps}
    # See decision 1 in the module docstring: the environment defines availability.
    # REQUIRED is unioned in because SWE-agent always offers edit and submit
    # whether or not this run happened to use them -- and because Task rejects a
    # required tool that is not available.
    available = (called - unavailable) | REQUIRED

    task = Task(
        name=row["instance_id"],
        required_tools=REQUIRED,
        available_tools=frozenset(available),
    )
    return Trace(task=task, steps=tuple(steps), succeeded=bool(row["target"])), row["exit_status"]


def load_traces(n: int = N_ROWS) -> tuple[list[Trace], list[str], int]:
    """Stream n rows and parse them. Returns (traces, exit_statuses, n_dropped)."""
    try:
        from datasets import load_dataset
    except ImportError:
        sys.exit("pip install datasets")

    rows = list(load_dataset(DATASET, split="train", streaming=True).take(n))
    traces, statuses, dropped = [], [], 0
    for row in rows:
        parsed = parse_trace(row)
        if parsed is None:
            dropped += 1
            continue
        trace, status = parsed
        traces.append(trace)
        statuses.append(status)
    return traces, statuses, dropped


def main() -> int:
    traces, statuses, dropped = load_traces()
    print(f"Parsed {len(traces):,} trajectories  ({dropped} dropped, no parseable action)\n")

    total_steps = sum(len(t.steps) for t in traces)
    errored = sum(sum(not s.ok for s in t.steps) for t in traces)
    print(f"  steps parsed        : {total_steps:,}")
    print(f"  steps with an error : {errored:,}  ({errored / max(total_steps, 1):.1%})")
    print(f"  distinct tools seen : {len({s.tool for t in traces for s in t.steps}):,}")

    print("\n  most-called tools:")
    for tool, n in Counter(s.tool for t in traces for s in t.steps).most_common(10):
        print(f"        {tool:<22s} {n:,}")

    # ------------------------------------------------------------- the profile
    result = profile(traces)
    print("\n\nFailure profile on real SWE-agent runs")
    print("=" * 46)
    print(result.summary())

    # --------------------------------- the point: an externally-derived check
    print("\n\nStage vs exit_status -- the label our rules never saw")
    print("=" * 68)
    grid: dict[str, Counter] = defaultdict(Counter)
    for trace, status in zip(traces, statuses):
        stage = classify(trace)
        if stage is Stage.NONE:
            continue
        grid[status][stage] += 1

    stages = [s for s in Stage if s is not Stage.NONE]
    header = "".join(f"{s.value[:12]:>14s}" for s in stages)
    print(f"  {'exit_status':<26s}{header}{'n':>7s}")
    for status in sorted(grid, key=lambda k: -sum(grid[k].values())):
        counts = grid[status]
        n = sum(counts.values())
        cells = "".join(f"{counts[s] / n:>13.0%} " for s in stages)
        print(f"  {status:<26s}{cells}{n:>6,}")

    print("\n  exit_status is emitted by SWE-agent, not derived from these rules.")
    print("  Structure here is the first non-circular evidence the taxonomy has had.")
    print("  A flat grid would mean the stages carry no information about how runs end.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

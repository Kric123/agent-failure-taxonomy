"""Establish what real SWE-agent trajectories can support, before classifying any.

The README of this repo states the limit of everything in it: the classifier
recovers 100% of synthetic traces, that agreement is circular because generator
and classifier were written from the same rules, and breaking the circle needs
traces from a real agent. This directory is that.

Dataset:
    nebius/SWE-agent-trajectories -- 80,036 runs of a SWE-agent-based system
    against GitHub issues, with the agent's actions, the environment's responses,
    and how the run ended.

Streamed, not downloaded: the full release is 5.3 GB and a few hundred runs are
enough to establish format.

The question this answers is which of the five attribution rules can fire on real
data at all. Three things have to be recoverable for the classifier to mean
anything here:

    available_tools   what the agent was permitted to call
    required_tools    what the task demanded  <- the one likely to be missing
    per-step errors   whether a call failed, and whether the agent adapted

Nothing is assumed about the action format. Candidate patterns are tried and
their hit rates reported, so the parser that gets written afterwards is built
against what is in the file rather than against what SWE-agent's docs say.

Usage:
    pip install datasets
    python studies/swebench/verify_traces.py
"""

from __future__ import annotations

import re
import sys
from collections import Counter

DATASET = "nebius/SWE-agent-trajectories"
N_ROWS = 300

EXPECTED_COLUMNS = {
    "instance_id",
    "model_name",
    "target",
    "trajectory",
    "exit_status",
    "generated_patch",
    "eval_logs",
}

# Candidate ways an action might be encoded in an assistant message. Each is
# tried against every assistant turn and the hit rate reported; the winner
# becomes the parser. Guessing this instead of measuring it is how a study ends
# up silently classifying 40% of its traces as "no action taken".
ACTION_PATTERNS = {
    "fenced code block": re.compile(r"```(?:bash)?\s*\n(.+?)\n```", re.S),
    "function call tag": re.compile(r"<function=([a-zA-Z_][\w]*)", re.S),
    "Action: prefix": re.compile(r"^Action:\s*(.+)$", re.M),
    "DISCUSSION block": re.compile(r"DISCUSSION\s*\n", re.S),
}

# Markers that an environment response reports a failure rather than a result.
ERROR_MARKERS = (
    "Your command ran successfully",  # explicit success; measures the other side
    "Your proposed edit has introduced new syntax error",  # explicit edit rejection
    "Traceback (most recent call last)",
    "command not found",
    "No such file or directory",
    "No executable found for",
    "SyntaxError",
    "is not a valid",
    "Error:",
)

# The release labels agent turns "ai", not "assistant". Assuming the latter made
# section 6 sample zero turns on the first run -- which is the entire reason this
# script measures instead of assuming. Both are accepted so the parser survives a
# format change.
AGENT_ROLES = {"ai", "assistant"}


def section(title: str) -> None:
    print(f"\n{title}\n{'-' * len(title)}")


def truncate(text: str, n: int = 500) -> str:
    text = text.strip()
    return text if len(text) <= n else text[:n] + f"\n    ... [{len(text) - n:,} more chars]"


def main() -> int:
    try:
        from datasets import load_dataset
    except ImportError:
        sys.exit("pip install datasets")

    print(f"Streaming {N_ROWS} rows from {DATASET}\n")
    stream = load_dataset(DATASET, split="train", streaming=True)
    rows = list(stream.take(N_ROWS))

    # ------------------------------------------------------------------ shape
    section("1. Columns")
    cols = set(rows[0].keys())
    missing = EXPECTED_COLUMNS - cols
    extra = cols - EXPECTED_COLUMNS
    print(f"  present : {sorted(cols)}")
    if missing:
        print(f"  MISSING : {sorted(missing)}")
    if extra:
        print(f"  extra   : {sorted(extra)}")

    # --------------------------------------------------- the external label
    section("2. exit_status -- the label NOT derived from our rules")
    for value, n in Counter(r["exit_status"] for r in rows).most_common():
        print(f"  {str(value):<28s} {n:4,}  ({n / len(rows):5.1%})")
    print("\n  This is emitted by SWE-agent itself. If stage attribution correlates")
    print("  with it, the circularity the README complains about is broken.")

    section("3. target (bool) and how it relates to exit_status")
    print(f"  target=True : {sum(r['target'] for r in rows):,} of {len(rows):,}")
    cross = Counter((r["exit_status"], r["target"]) for r in rows)
    for (status, target), n in sorted(cross.items()):
        print(f"  {str(status):<28s} target={str(target):<5s} {n:4,}")

    section("4. eval_logs -- is the resolved/unresolved outcome recoverable?")
    have = [r for r in rows if r["eval_logs"]]
    print(f"  non-empty eval_logs: {len(have):,} of {len(rows):,}")
    if have:
        print(f"  median length: {sorted(len(r['eval_logs']) for r in have)[len(have) // 2]:,} chars")
        print("\n  first eval_logs, truncated:")
        print("    " + truncate(have[0]["eval_logs"], 400).replace("\n", "\n    "))

    # ------------------------------------------------------ trajectory shape
    section("5. Trajectory structure")
    roles = Counter()
    lengths = []
    for r in rows:
        traj = r["trajectory"]
        lengths.append(len(traj))
        roles.update(m["role"] for m in traj)
    lengths.sort()
    print(f"  messages per trajectory: min={lengths[0]}  median={lengths[len(lengths) // 2]}  max={lengths[-1]}")
    print("  role counts across all trajectories:")
    for role, n in roles.most_common():
        print(f"        {role:<12s} {n:,}")

    first = rows[0]["trajectory"]
    print(f"\n  role sequence of the first trajectory: {[m['role'] for m in first][:12]}")

    # -------------------------------------------------------- action format
    section("6. How is an action encoded? (measured, not assumed)")
    assistant = [m["text"] for r in rows for m in r["trajectory"] if m["role"] in AGENT_ROLES]
    print(f"  agent turns sampled: {len(assistant):,}")
    for name, pattern in ACTION_PATTERNS.items():
        hits = sum(bool(pattern.search(t)) for t in assistant)
        print(f"  {name:<22s} {hits:6,}  ({hits / max(len(assistant), 1):5.1%})")

    print("\n  first two assistant turns, verbatim:")
    for text in assistant[:2]:
        print("\n    " + "-" * 60)
        print("    " + truncate(text, 600).replace("\n", "\n    "))

    # --------------------------------------------------- observation format
    section("7. How does the environment report failure?")
    user_turns = [m["text"] for r in rows for m in r["trajectory"] if m["role"] == "user"]
    print(f"  environment turns sampled: {len(user_turns):,}")
    for marker in ERROR_MARKERS:
        n = sum(marker in t for t in user_turns)
        print(f"  {marker[:40]:<42s} {n:6,}  ({n / max(len(user_turns), 1):5.1%})")

    print("\n  most common opening lines of environment turns:")
    openers = Counter(t.strip().split("\n")[0][:70] for t in user_turns if t.strip())
    for line, n in openers.most_common(8):
        print(f"        {n:5,}  {line}")

    # ------------------------------------------------- what the rules need
    section("8. Which attribution rules can fire on this data?")
    print("  rule 1  tool_selection  -- needs available_tools. SWE-agent has a fixed")
    print("                             command set; an unrecognised command is")
    print("                             observable in the environment response.")
    print("  rule 2  planning        -- needs required_tools. SWE-bench tasks do NOT")
    print("                             declare these. A defensible substitute is")
    print("                             {edit, submit}: a run that never edits a file")
    print("                             or never submits never formed an approach.")
    print("                             THIS IS A MODELLING CHOICE, NOT A FACT.")
    print("  rule 3  recovery        -- needs per-step error + whether the next action")
    print("                             differed. Both recoverable from the transcript.")
    print("  rule 4  execution       -- same inputs as rule 3.")
    print("  rule 5  planning        -- fallback; needs only success/failure.")

    section("Verdict")
    print("  Read sections 6 and 7 before writing the parser. The action pattern with")
    print("  the highest hit rate is the format; anything below ~95% means traces are")
    print("  being silently dropped and the profile will be measuring the parser.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

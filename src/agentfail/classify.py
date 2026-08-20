"""Attribute a failed agent run to the stage that caused it.

Most agent evaluations report pass or fail. That tells you the run broke, not
what to fix, and the fixes are entirely different: an agent that never formed a
viable plan needs different work from one that had a plan and fumbled a single
tool call.

The rules below are opinionated and the ordering is the opinion. They are stated
explicitly rather than buried, because reasonable people would order them
differently and anyone using this should be able to disagree on the record.
"""

from __future__ import annotations

from .trace import Stage, Trace

__all__ = ["classify", "explain"]


def _adapted_after_error(trace: Trace, error_index: int) -> bool:
    """Did the agent try something different after a step failed?

    Repeating the identical call is not adaptation. Neither is stopping.
    """
    after = trace.steps[error_index + 1 :]
    if not after:
        return False
    failed = trace.steps[error_index]
    return any(s.tool != failed.tool or s.args != failed.args for s in after)


def classify(trace: Trace) -> Stage:
    """Return the stage responsible for a failed run.

    Successful runs return :attr:`Stage.NONE`.

    The rules, in the order applied:

    1. **Tool selection** -- the agent called a tool the task never offered.
       Checked first because a hallucinated tool is unambiguous evidence,
       regardless of what else went wrong.
    2. **Planning** -- the agent stopped without ever attempting every required
       tool, and no tool error explains the omission. Nothing downstream can
       succeed if the plan was never viable.
    3. **Recovery** -- a call failed and the agent neither retried differently
       nor continued. It had the information needed to adapt and did not.
    4. **Execution** -- a call failed, the agent did try something else, and the
       run still failed. The agent behaved reasonably; the tools did not.
    5. **Planning** (fallback) -- every required tool ran cleanly and the task
       still failed, so the approach itself was wrong.
    """
    if trace.succeeded:
        return Stage.NONE

    called = set(trace.tools_called)

    # 1. A tool that was never on offer.
    if called - trace.task.available_tools:
        return Stage.TOOL_SELECTION

    error_index = trace.first_error_index

    # 2. Never attempted the full plan, and no error cut it short.
    if not trace.task.required_tools <= called and error_index is None:
        return Stage.PLANNING

    if error_index is not None:
        # 3 / 4. Something errored; the question is whether the agent responded.
        return Stage.EXECUTION if _adapted_after_error(trace, error_index) else Stage.RECOVERY

    # 5. Clean run, right tools, wrong outcome.
    return Stage.PLANNING


def explain(trace: Trace) -> str:
    """One sentence naming the stage and the evidence for it."""
    stage = classify(trace)
    if stage is Stage.NONE:
        return "succeeded"

    called = set(trace.tools_called)
    if stage is Stage.TOOL_SELECTION:
        bad = sorted(called - trace.task.available_tools)
        return f"called unavailable tool(s): {', '.join(bad)}"

    idx = trace.first_error_index
    if stage is Stage.RECOVERY:
        step = trace.steps[idx]
        after = len(trace.steps) - idx - 1
        tail = "stopped" if after == 0 else f"repeated the same call {after} more time(s)"
        return f"{step.tool} failed ({step.error}) and the agent {tail}"

    if stage is Stage.EXECUTION:
        step = trace.steps[idx]
        return f"{step.tool} failed ({step.error}); the agent adapted but the run still failed"

    missing = sorted(trace.task.required_tools - called)
    if missing:
        return f"never attempted required tool(s): {', '.join(missing)}"
    return "ran every required tool without error and still failed; the approach was wrong"

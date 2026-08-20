"""Tests for stage attribution.

Two groups. The first pins the documented rules against hand-built traces. The
second, under AMBIGUITY, covers runs where more than one stage could fairly be
blamed; those tests assert the *documented precedence*, not a universal truth,
and they exist so that changing the ordering breaks a test loudly instead of
silently changing everyone's numbers.
"""

import pytest

from agentfail.classify import classify, explain
from agentfail.trace import Stage, Step, Task, Trace

TASK = Task(
    name="book",
    required_tools=frozenset({"search", "book"}),
    available_tools=frozenset({"search", "book", "weather"}),
)


def trace(steps, succeeded=False, task=TASK):
    return Trace(task, tuple(steps), succeeded)


# --- the documented rules ----------------------------------------------------

def test_success_has_no_stage():
    assert classify(trace([Step("search"), Step("book")], succeeded=True)) is Stage.NONE
    assert explain(trace([Step("search")], succeeded=True)) == "succeeded"


def test_unavailable_tool_is_tool_selection():
    t = trace([Step("search"), Step("teleport")])
    assert classify(t) is Stage.TOOL_SELECTION
    assert "teleport" in explain(t)


def test_missing_required_tool_with_no_error_is_planning():
    t = trace([Step("search")])
    assert classify(t) is Stage.PLANNING
    assert "book" in explain(t)


def test_error_then_stop_is_recovery():
    t = trace([Step("search"), Step("book", ok=False, error="401")])
    assert classify(t) is Stage.RECOVERY
    assert "stopped" in explain(t)


def test_error_then_identical_retry_is_recovery():
    """Repeating the same failing call is not adaptation."""
    failed = Step("book", {"id": 1}, ok=False, error="401")
    assert classify(trace([failed, failed])) is Stage.RECOVERY


def test_error_then_different_attempt_is_execution():
    t = trace([
        Step("book", {"id": 1}, ok=False, error="503"),
        Step("search"),
        Step("book", {"id": 2}),
    ])
    assert classify(t) is Stage.EXECUTION
    assert "adapted" in explain(t)


def test_changed_args_count_as_adaptation():
    """Same tool, different arguments, is a different attempt."""
    t = trace([
        Step("book", {"id": 1}, ok=False, error="503"),
        Step("book", {"id": 2}),
    ])
    assert classify(t) is Stage.EXECUTION


def test_clean_run_that_still_failed_is_planning():
    t = trace([Step("search"), Step("book")])
    assert classify(t) is Stage.PLANNING
    assert "approach was wrong" in explain(t)


# --- AMBIGUITY: where reasonable people would disagree -----------------------

def test_hallucinated_tool_outranks_an_execution_error():
    """Both apply. The rules put tool selection first.

    A run that invents a tool AND errors could be called either. Calling an
    unavailable tool is unambiguous evidence about the agent, whereas an error
    may say more about the tool than the agent, so tool selection wins.
    Contestable; asserted so a change to the ordering is deliberate.
    """
    t = trace([Step("book", ok=False, error="503"), Step("teleport")])
    assert classify(t) is Stage.TOOL_SELECTION


def test_error_outranks_an_incomplete_plan():
    """An error that stops the run explains the missing tool.

    The agent never called 'book', which looks like a planning failure, but
    'search' erroring first is a sufficient explanation. Blaming planning here
    would punish the agent for something it never got to attempt.
    """
    t = trace([Step("search", ok=False, error="timeout")])
    assert classify(t) is Stage.RECOVERY
    assert classify(t) is not Stage.PLANNING


def test_recovery_outranks_execution_when_no_adaptation():
    """Both involve a tool error; only one involves the agent ignoring it."""
    gave_up = trace([Step("book", ok=False, error="503")])
    adapted = trace([Step("book", {"a": 1}, ok=False, error="503"), Step("book", {"a": 2})])
    assert classify(gave_up) is Stage.RECOVERY
    assert classify(adapted) is Stage.EXECUTION


def test_stage_ordering_is_stable():
    """The precedence relied on above, pinned explicitly."""
    order = [s.order for s in (Stage.PLANNING, Stage.TOOL_SELECTION, Stage.EXECUTION, Stage.RECOVERY)]
    assert order == sorted(order)
    assert Stage.NONE.order > Stage.RECOVERY.order


# --- schema validation -------------------------------------------------------

def test_step_rejects_contradictory_state():
    with pytest.raises(ValueError, match="successful step cannot carry an error"):
        Step("x", ok=True, error="boom")
    with pytest.raises(ValueError, match="failed step must say what went wrong"):
        Step("x", ok=False)


def test_task_rejects_unreachable_requirements():
    with pytest.raises(ValueError, match="requires tools it cannot reach"):
        Task("bad", frozenset({"fly"}), frozenset({"walk"}))

"""Round-trip tests: does the injected failure mix come back out?

Read test_perfect_accuracy_is_not_evidence_of_correctness first. It states the
limit of everything else in this file.
"""

from collections import Counter

import pytest

from agentfail.aggregate import profile
from agentfail.classify import classify
from agentfail.synthetic import DEFAULT_TASK, FailureMix, simulate
from agentfail.trace import Stage


def test_perfect_accuracy_is_not_evidence_of_correctness():
    """The generator and the classifier share their rules, so agreement is circular.

    What a 100% score here does establish: the rules are deterministic,
    self-consistent, and applied in the documented order. What it cannot
    establish: that the rules match how a human would label a real agent run.
    That needs human-labelled traces from a real agent, which this repo does
    not ship. The number is a regression guard, not a validation.
    """
    traces = simulate(FailureMix(planning=0.25, recovery=0.25), n_traces=500, seed=0)
    accuracy = sum(classify(lt.trace) is lt.true_stage for lt in traces) / len(traces)
    assert accuracy == 1.0, "a drop here means the rules changed, not that they improved"


@pytest.mark.parametrize(
    "mix",
    [
        FailureMix(planning=0.30),
        FailureMix(tool_selection=0.30),
        FailureMix(execution=0.30),
        FailureMix(recovery=0.30),
        FailureMix(planning=0.15, tool_selection=0.15, execution=0.15, recovery=0.15),
    ],
)
def test_recovers_injected_distribution(mix):
    traces = simulate(mix, n_traces=2000, seed=3)
    counts = Counter(classify(lt.trace) for lt in traces)
    n = len(traces)
    for stage, injected in (
        (Stage.PLANNING, mix.planning),
        (Stage.TOOL_SELECTION, mix.tool_selection),
        (Stage.EXECUTION, mix.execution),
        (Stage.RECOVERY, mix.recovery),
    ):
        assert counts.get(stage, 0) / n == pytest.approx(injected, abs=0.03)


def test_success_rate_matches_the_mix():
    mix = FailureMix(planning=0.10, recovery=0.20)
    prof = profile([lt.trace for lt in simulate(mix, n_traces=2000, seed=4)])
    assert prof.success_rate == pytest.approx(mix.success_rate, abs=0.03)


def test_dominant_stage_is_the_one_injected_most():
    mix = FailureMix(planning=0.05, tool_selection=0.05, execution=0.05, recovery=0.40)
    prof = profile([lt.trace for lt in simulate(mix, n_traces=1500, seed=5)])
    assert prof.dominant is Stage.RECOVERY


def test_shares_are_of_failures_not_of_runs():
    """A fleet at 90% success should still report a full breakdown of the 10%."""
    mix = FailureMix(recovery=0.10)
    prof = profile([lt.trace for lt in simulate(mix, n_traces=2000, seed=6)])
    assert prof.success_rate == pytest.approx(0.90, abs=0.03)
    assert prof.share(Stage.RECOVERY) == pytest.approx(1.0, abs=0.02)


def test_all_success_has_no_dominant_stage():
    prof = profile([lt.trace for lt in simulate(FailureMix(), n_traces=200, seed=7)])
    assert prof.success_rate == 1.0
    assert prof.dominant is None
    assert "No failures" in prof.summary()


def test_mix_rejects_impossible_rates():
    with pytest.raises(ValueError, match="cannot exceed 1.0"):
        FailureMix(planning=0.6, recovery=0.6)
    with pytest.raises(ValueError, match=r"must be in \[0, 1\]"):
        FailureMix(planning=-0.1)


def test_profile_rejects_empty_input():
    with pytest.raises(ValueError, match="at least one trace"):
        profile([])


def test_simulate_rejects_zero_traces():
    with pytest.raises(ValueError, match="n_traces must be >= 1"):
        simulate(FailureMix(), n_traces=0)


def test_default_task_is_self_consistent():
    assert DEFAULT_TASK.required_tools <= DEFAULT_TASK.available_tools

"""The failure mode M x N exists to prevent, demonstrated rather than asserted in prose.

Groce & Holmes (QRS 2020, https://agroce.github.io/qrs20-2.pdf):

    "Delta-debugging can easily act as a flakiness multiplier. ... we have often observed
    delta-debugging taking a test that had such a high probability of failure that we were
    unaware it was 'flaky' ... and transforming it into a test that only failed once in
    every 10 to 20 executions."

The landscape below is the simplest thing that produces it. A failure needs a trigger unit
*and* enough surrounding bulk:

======================================  =================
subset                                  P(fail)
======================================  =================
trigger present, >= 3 support units     0.995
trigger present, fewer support units    0.45   <- the trap
trigger absent                          0.01
======================================  =================

A single round of K=8 out of N=10 accepts a 0.45 subset about 2.7% of the time. That sounds
negligible until you remember a reduction performs hundreds of subset evaluations and never
backtracks: one lucky accept and the reducer is, in their words, "stuck with the error". Three
independent rounds accept it about 0.002% of the time.

Both arms run here, over the same seeds, against the same landscape. The K-of-N arm is not a
straw man: it is this project's own ``--stats-mode kofn``, which is what the ICSE 2026 method
specifies. The difference in the counts below is the whole argument for the default.
"""

from __future__ import annotations

import pytest

from conftest import bernoulli, marker_tree, present_markers
from mincontext.errors import BaselineNotReproducedError
from mincontext.oracle import CallBudget, Oracle
from mincontext.predicate import FailurePredicate, PredicateSource
from mincontext.providers.mock import MockProvider
from mincontext.reduce import reduce_context

UNITS = [f"u{i}" for i in range(12)]
TRIGGER = "u7"
SUPPORT = frozenset({"u0", "u1", "u2", "u3", "u4"})

P_STRONG = 0.995
P_MARGINAL = 0.45
P_ABSENT = 0.01

#: A final reduction whose true failure probability is below this has been degraded: it is a
#: weaker bug than the one the user started with, which is precisely the reported harm.
DEGRADED_BELOW = 0.8

SEEDS = list(range(40))


def true_probability(subset: frozenset[str]) -> float:
    if TRIGGER not in subset:
        return P_ABSENT
    return P_STRONG if len(subset & SUPPORT) >= 3 else P_MARGINAL


def _responder(run_seed: int):  # type: ignore[no-untyped-def]
    def respond(prompt: str, repeat_index: int) -> str:
        subset = present_markers(prompt, UNITS)
        probability = true_probability(subset)
        return "FAIL" if bernoulli(probability, run_seed, sorted(subset), repeat_index) else "OK"

    return respond


def _predicate() -> FailurePredicate:
    return FailurePredicate(
        id="fails",
        type="contains",
        spec={"value": "FAIL"},
        source=PredicateSource.CLI,
    )


def _reduce_once(mode: str, run_seed: int) -> frozenset[str]:
    """One full reduction. Returns the surviving marker units."""
    tree = marker_tree(UNITS)
    oracle = Oracle(
        tree,
        MockProvider(_responder(run_seed)),
        _predicate(),
        budget=CallBudget(),
        trials=10,
        threshold=8,
        rounds=3,
        stats_mode=mode,
        stochastic=True,
    )
    result = reduce_context(tree, oracle, unit_order="flat", max_level=0)
    return frozenset(unit_id for unit_id in UNITS if unit_id in result.kept)


def _degraded_runs(mode: str) -> tuple[int, int, list[float]]:
    degraded = 0
    gate_aborts = 0
    probabilities: list[float] = []
    for seed in SEEDS:
        try:
            survivors = _reduce_once(mode, seed)
        except BaselineNotReproducedError:
            gate_aborts += 1
            continue
        probability = true_probability(survivors)
        probabilities.append(probability)
        if probability < DEGRADED_BELOW:
            degraded += 1
    return degraded, gate_aborts, probabilities


@pytest.mark.slow
def test_kofn_degrades_the_failure_and_mxn_does_not() -> None:
    kofn_degraded, kofn_aborts, kofn_probabilities = _degraded_runs("kofn")
    mxn_degraded, mxn_aborts, mxn_probabilities = _degraded_runs("mxn")

    assert kofn_aborts == 0 and mxn_aborts == 0, "the baseline gate should pass on P(fail)=0.995"
    assert len(kofn_probabilities) == len(SEEDS)
    assert len(mxn_probabilities) == len(SEEDS)

    # The reported harm: K-of-N hands back reproducers that fail less than half the time.
    assert kofn_degraded > 0, (
        "K-of-N did not degrade any run at these seeds, so this test is no longer demonstrating "
        "the effect it claims to. Re-tune the landscape rather than deleting the assertion."
    )
    assert min(kofn_probabilities) <= P_MARGINAL

    # M x N pays three rounds and gets every run back intact.
    assert mxn_degraded == 0
    assert min(mxn_probabilities) >= P_STRONG
    assert mxn_degraded < kofn_degraded


@pytest.mark.slow
def test_a_marginal_subset_is_accepted_by_kofn_and_rejected_by_mxn() -> None:
    """The mechanism on its own, without a reduction wrapped around it.

    Evaluate one fixed subset whose true failure probability is 0.45, over many seeds, and
    count how often each mode calls it failure-inducing.
    """
    marginal = frozenset({TRIGGER})
    assert true_probability(marginal) == P_MARGINAL

    accepts = {"kofn": 0, "mxn": 0}
    trials = 120
    for mode in accepts:
        for seed in range(trials):
            tree = marker_tree(UNITS)
            oracle = Oracle(
                tree,
                MockProvider(_responder(seed)),
                _predicate(),
                trials=10,
                threshold=8,
                rounds=3,
                stats_mode=mode,
                stochastic=True,
            )
            kept = frozenset(tree.all_ids()) - {u for u in UNITS if u not in marginal}
            if oracle.evaluate(kept).reproduced:
                accepts[mode] += 1

    assert accepts["kofn"] > 0, "K-of-N never got a lucky round; the trap is not being exercised"
    assert accepts["mxn"] == 0
    assert accepts["mxn"] < accepts["kofn"]


def test_inconclusive_verdicts_are_counted_not_swallowed() -> None:
    """A marginal subset that fails some of the time is recorded as inconclusive.

    Treating it as "did not reproduce" is the safe choice for the search; counting it is what
    stops a very flaky failure being minimised into a confident lie. The count is deliberately
    conservative: the within-round early exit can stop before any failure has been seen, in
    which case the verdict is a plain "did not reproduce". So this asserts the counter tracks
    the grey-zone verdicts it does see, not that it sees all of them.
    """
    verdicts: dict[str, int] = {}
    for seed in range(30):
        tree = marker_tree(UNITS)
        oracle = Oracle(
            tree,
            MockProvider(_responder(seed)),
            _predicate(),
            trials=10,
            threshold=8,
            rounds=3,
            stats_mode="mxn",
            stochastic=True,
        )
        kept = frozenset(tree.all_ids()) - {u for u in UNITS if u != TRIGGER}
        result = oracle.evaluate(kept)

        verdicts[result.verdict.value] = verdicts.get(result.verdict.value, 0) + 1
        assert not result.reproduced, "a P(fail)=0.45 subset must never clear three rounds"
        assert oracle.inconclusive == (1 if result.verdict.value == "inconclusive" else 0)
        assert oracle.evaluations == 1
        if result.verdict.value == "inconclusive":
            assert result.failures > 0

    assert verdicts.get("inconclusive", 0) > 0, "the grey zone was never reached"
    assert "reproduced" not in verdicts

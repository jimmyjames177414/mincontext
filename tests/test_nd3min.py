"""ND3MIN: ddmin driven by a repeated-trial oracle.

The reducer's contract under a probabilistic oracle is narrower than under a deterministic
one, and worth stating precisely:

* it converges, and it terminates;
* it never returns a subset the oracle rejected;
* it respects K/N, in the sense that acceptance always required K failures out of N;
* it reports a partial result rather than raising when the call budget runs out.

It is *not* guaranteed to find the same answer twice at different seeds. Pretending otherwise
would be the dishonest version of this test file.
"""

from __future__ import annotations

import pytest

from conftest import bernoulli, marker_tree, present_markers
from mincontext.errors import BudgetExhausted
from mincontext.oracle import CallBudget, Oracle
from mincontext.predicate import FailurePredicate, PredicateSource
from mincontext.providers.mock import MockProvider
from mincontext.reduce import reduce_context
from mincontext.reduce.nd3min import nd3min

UNITS = [f"u{i}" for i in range(10)]
NEEDED = frozenset({"u2", "u6"})


def _predicate() -> FailurePredicate:
    return FailurePredicate(
        id="fails", type="contains", spec={"value": "FAIL"}, source=PredicateSource.CLI
    )


def _responder(probability: float, seed: int):  # type: ignore[no-untyped-def]
    def respond(prompt: str, repeat_index: int) -> str:
        subset = present_markers(prompt, UNITS)
        p = probability if subset >= NEEDED else 0.0
        return "FAIL" if bernoulli(p, seed, sorted(subset), repeat_index) else "OK"

    return respond


def _run(probability: float, seed: int, **kwargs: object):  # type: ignore[no-untyped-def]
    tree = marker_tree(UNITS)
    oracle = Oracle(
        tree,
        MockProvider(_responder(probability, seed)),
        _predicate(),
        trials=int(kwargs.pop("trials", 10)),
        threshold=int(kwargs.pop("threshold", 8)),
        rounds=int(kwargs.pop("rounds", 3)),
        stats_mode=str(kwargs.pop("stats_mode", "mxn")),
        budget=kwargs.pop("budget", None),  # type: ignore[arg-type]
        stochastic=True,
    )
    result = reduce_context(tree, oracle, unit_order="flat", max_level=0, **kwargs)  # type: ignore[arg-type]
    return oracle, result, frozenset(u for u in UNITS if u in result.kept)


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4, 5, 6, 7])
def test_converges_to_the_units_the_failure_actually_needs(seed: int) -> None:
    _, result, survivors = _run(0.99, seed)
    assert survivors == NEEDED
    assert result.final.reproduced
    assert not result.partial


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_never_drops_a_unit_the_failure_needs(seed: int) -> None:
    """The one property that must hold at every probability we are willing to run at."""
    _, _, survivors = _run(0.9, seed)
    assert survivors >= NEEDED


def test_every_accepted_step_cleared_the_threshold() -> None:
    oracle, result, _ = _run(0.99, 0)
    for kept, verdict in oracle.memo.items():
        if kept == result.kept:
            assert verdict.reproduced
        if verdict.reproduced:
            assert all(f >= oracle.k for f in verdict.round_failures)
            assert verdict.rounds_run == oracle.m


def test_kofn_mode_runs_exactly_one_round() -> None:
    oracle, _, _ = _run(0.99, 0, stats_mode="kofn")
    assert oracle.m == 1
    assert all(v.rounds_run == 1 for v in oracle.memo.values())


def test_budget_exhaustion_yields_a_partial_result_not_an_exception() -> None:
    _, result, survivors = _run(0.99, 0, budget=CallBudget(max_calls=120))
    assert result.partial
    assert survivors >= NEEDED
    assert len(survivors) < len(UNITS), "some reduction should have happened before the cap"
    assert any(step.budget_exhausted for step in result.steps)


def test_nd3min_returns_the_best_result_seen_before_the_budget_ran_out() -> None:
    seen: list[int] = []

    def test(subset: tuple[str, ...]) -> bool:
        seen.append(len(subset))
        if len(seen) > 6:
            raise BudgetExhausted("stop")
        return len(subset) >= 4

    run = nd3min(list("abcdefgh"), test)
    assert run.budget_exhausted
    assert len(run.result) <= 8
    assert run.steps == len(run.accepted)


def test_nd3min_reports_the_reduction_path() -> None:
    run = nd3min(list(range(16)), lambda s: 5 in s)
    assert not run.budget_exhausted
    assert list(run.result) == [5]
    assert run.steps > 0
    assert [size for _, size in run.accepted][-1] == 1

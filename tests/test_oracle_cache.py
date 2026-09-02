"""The cache-key correctness trap.

Caching a stochastic model's response and reusing it across repeats does not merely waste an
opportunity, it silently destroys the statistics: ten repeats become one sample counted ten
times, every rate collapses to 0% or 100%, and the oracle stops measuring anything. Nothing
about the run looks wrong from the outside, which is what makes it worth a dedicated test.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from conftest import marker_tree
from mincontext.cache import ResponseCache, cache_key
from mincontext.cxs import ModelDescriptor
from mincontext.oracle import Oracle
from mincontext.predicate import FailurePredicate, PredicateSource
from mincontext.providers.mock import MockProvider

UNITS = ["a", "b", "c"]


def _descriptor() -> ModelDescriptor:
    return ModelDescriptor(provider="mock", model="m", params={"temperature": 0.7})


def _predicate() -> FailurePredicate:
    return FailurePredicate(
        id="fails", type="contains", spec={"value": "FAIL"}, source=PredicateSource.CLI
    )


def _alternating(prompt: str, repeat_index: int) -> str:
    """Fails on even repeats, passes on odd ones: a maximally obvious stochastic model."""
    return "FAIL" if repeat_index % 2 == 0 else "OK"


def test_repeat_index_changes_the_key_when_stochastic() -> None:
    model = _descriptor()
    keys = {cache_key(model, "a" * 64, i, include_repeat=True) for i in range(5)}
    assert len(keys) == 5


def test_repeat_index_is_ignored_when_the_run_is_declared_deterministic() -> None:
    model = _descriptor()
    keys = {cache_key(model, "a" * 64, i, include_repeat=False) for i in range(5)}
    assert len(keys) == 1


def test_key_depends_on_model_identity_and_prompt() -> None:
    base = cache_key(_descriptor(), "a" * 64, 0, include_repeat=True)
    other_prompt = cache_key(_descriptor(), "b" * 64, 0, include_repeat=True)
    other_model = cache_key(
        ModelDescriptor(provider="mock", model="different", params={"temperature": 0.7}),
        "a" * 64,
        0,
        include_repeat=True,
    )
    other_params = cache_key(
        ModelDescriptor(provider="mock", model="m", params={"temperature": 0.0}),
        "a" * 64,
        0,
        include_repeat=True,
    )
    assert len({base, other_prompt, other_model, other_params}) == 4


def test_a_stochastic_run_with_a_cache_still_sees_every_sample(tmp_path: Path) -> None:
    """The regression this file exists for.

    With ``stochastic=True`` the ten repeats are ten distinct cache keys, so a warm cache
    changes cost and nothing else. The observed failure count must equal the uncached count.
    """
    results = []
    for enabled in (False, True):
        tree = marker_tree(UNITS)
        cache = ResponseCache(tmp_path / f"c{enabled}", enabled=enabled)
        oracle = Oracle(
            tree,
            MockProvider(_alternating),
            _predicate(),
            cache=cache,
            trials=10,
            threshold=5,
            rounds=1,
            stats_mode="kofn",
            stochastic=True,
        )
        result = oracle.evaluate(frozenset(tree.all_ids()), complete=True)
        cache.close()
        results.append((result.failures, result.trials))

    assert results[0] == results[1] == (5, 10)


def test_declaring_determinism_wrongly_is_what_the_bug_would_look_like(tmp_path: Path) -> None:
    """Documents the failure mode, so the guard above is not just asserting current behaviour.

    ``stochastic=False`` is the user promising the endpoint is deterministic. Under that
    promise one sample is reused for every repeat, and the alternating model's true 50% rate
    is reported as 100%. That is the number a repeat-blind cache key would produce for every
    run, silently.
    """
    tree = marker_tree(UNITS)
    cache = ResponseCache(tmp_path / "wrong", enabled=True)
    oracle = Oracle(
        tree,
        MockProvider(_alternating),
        _predicate(),
        cache=cache,
        trials=10,
        threshold=5,
        rounds=1,
        stats_mode="kofn",
        stochastic=False,
    )
    result = oracle.evaluate(frozenset(tree.all_ids()), complete=True)
    cache.close()

    assert result.failures == 10, "expected the single cached sample to be counted ten times"
    assert result.rate == 1.0


def test_a_warm_cache_removes_model_calls_but_not_trials(tmp_path: Path) -> None:
    tree = marker_tree(UNITS)
    provider = MockProvider(_alternating)
    cache = ResponseCache(tmp_path / "warm", enabled=True)
    kept = frozenset(tree.all_ids())

    first = Oracle(
        tree,
        provider,
        _predicate(),
        cache=cache,
        trials=6,
        threshold=3,
        rounds=1,
        stats_mode="kofn",
        stochastic=True,
    )
    first.evaluate(kept, complete=True)
    calls_after_first = provider.calls
    assert calls_after_first == 6

    second = Oracle(
        tree,
        provider,
        _predicate(),
        cache=cache,
        trials=6,
        threshold=3,
        rounds=1,
        stats_mode="kofn",
        stochastic=True,
    )
    second_result = second.evaluate(kept, complete=True)
    cache.close()

    assert provider.calls == calls_after_first, "a warm cache should have made no model calls"
    assert second_result.trials == 6
    assert second.budget.used == 0, "cache hits must not be charged against --max-calls"


def test_a_disabled_cache_reports_only_misses() -> None:
    cache = ResponseCache(enabled=False)
    assert cache.get("anything") is None
    assert (cache.hits, cache.misses) == (0, 1)
    cache.put("anything", None)  # type: ignore[arg-type]  # no-op when disabled
    assert cache.get("anything") is None


@pytest.mark.parametrize("include_repeat", [True, False])
def test_keys_are_hex_sha256(include_repeat: bool) -> None:
    key = cache_key(_descriptor(), "f" * 64, 3, include_repeat=include_repeat)
    assert len(key) == 64
    assert set(key) <= set("0123456789abcdef")

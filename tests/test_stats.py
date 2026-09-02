"""Wilson score intervals, checked against values that can be looked up independently."""

from __future__ import annotations

import pytest

from mincontext.stats import format_rate, wilson_interval


def test_ten_out_of_ten_is_not_a_degenerate_interval() -> None:
    """The published 95% Wilson interval for 10/10 is [0.7225, 1.0].

    This is the case that motivates using Wilson at all: the Wald interval collapses to
    [1.0, 1.0] here and would let a reproducer claim certainty from ten samples.
    """
    low, high = wilson_interval(10, 10)
    assert low == pytest.approx(0.7225, abs=5e-4)
    assert high == pytest.approx(1.0, abs=1e-9)


def test_zero_out_of_ten() -> None:
    low, high = wilson_interval(0, 10)
    assert low == pytest.approx(0.0, abs=1e-9)
    assert high == pytest.approx(0.2775, abs=5e-4)


def test_seventeen_of_twenty() -> None:
    low, high = wilson_interval(17, 20)
    assert low == pytest.approx(0.6396, abs=5e-4)
    assert high == pytest.approx(0.9476, abs=5e-4)


def test_half_of_a_hundred_is_symmetric_about_a_half() -> None:
    low, high = wilson_interval(50, 100)
    assert (low + high) / 2 == pytest.approx(0.5, abs=1e-9)


def test_interval_narrows_as_n_grows() -> None:
    narrow = wilson_interval(80, 100)
    wide = wilson_interval(8, 10)
    assert (narrow[1] - narrow[0]) < (wide[1] - wide[0])


def test_no_trials_means_no_information() -> None:
    assert wilson_interval(0, 0) == (0.0, 1.0)
    assert format_rate(0, 0) == "0/0 (no trials)"


def test_format_rate_never_prints_a_bare_percentage() -> None:
    assert format_rate(17, 20) == "17/20 (85%, 95% CI [64%, 95%])"


@pytest.mark.parametrize(
    ("successes", "trials"),
    [(-1, 10), (11, 10), (5, -1)],
)
def test_nonsense_inputs_are_rejected(successes: int, trials: int) -> None:
    with pytest.raises(ValueError):
        wilson_interval(successes, trials)

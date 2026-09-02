"""Classical ddmin against deterministic oracles with known 1-minimal answers."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from mincontext.reduce.ddmin import ddmin, split_into


def test_split_into_covers_everything_in_order_with_no_empty_chunks() -> None:
    for n in range(1, 8):
        chunks = split_into(list(range(7)), n)
        assert all(chunks)
        assert [x for chunk in chunks for x in chunk] == list(range(7))
        assert len(chunks) <= n


def test_single_culprit_character() -> None:
    """Zeller's textbook shape: a string fails because of one character in it."""
    result = ddmin(list("1234567890"), lambda s: "7" in s)
    assert list(result) == ["7"]


def test_two_characters_that_only_fail_together() -> None:
    result = ddmin(list("1234567890"), lambda s: "1" in s and "7" in s)
    assert sorted(result) == ["1", "7"]


def test_html_input_reduces_to_the_failing_tag() -> None:
    """The canonical Mozilla case from the delta debugging paper, at character granularity."""
    source = '<SELECT NAME="priority" MULTIPLE SIZE=7>'
    result = ddmin(list(source), lambda s: "".join(s).startswith("<SELECT"))
    assert "".join(result) == "<SELECT"


def test_result_is_one_minimal() -> None:
    """No single remaining element can be dropped without the failure going away."""
    elements = list(range(20))

    def test(subset: Sequence[int]) -> bool:
        return {3, 11, 17}.issubset(set(subset))

    result = ddmin(elements, lambda s: test(s))
    assert sorted(result) == [3, 11, 17]
    for i in range(len(result)):
        without = result[:i] + result[i + 1 :]
        assert not test(without)


def test_duplicate_elements_are_handled_by_position_not_value() -> None:
    """A naive identity-based complement would delete every copy of a repeated element.

    ``["a", "b", "a", "c", "a"]`` needs exactly two of the three ``"a"`` elements, so an
    implementation that removed chunks by value would either keep all three or lose all
    three, and could never land on two.
    """
    elements = ["a", "b", "a", "c", "a"]
    result = ddmin(elements, lambda s: s.count("a") >= 2)
    assert list(result) == ["a", "a"]
    for i in range(len(result)):
        assert (result[:i] + result[i + 1 :]).count("a") < 2, "result is not 1-minimal"


def test_nothing_to_do_when_the_input_is_already_one_element() -> None:
    assert list(ddmin(["x"], lambda s: True)) == ["x"]
    assert list(ddmin([], lambda s: True)) == []


def test_on_step_reports_every_accepted_reduction() -> None:
    steps: list[tuple[str, int]] = []
    ddmin(
        list(range(16)),
        lambda s: 9 in s,
        on_step=lambda phase, current: steps.append((phase, len(current))),
    )
    assert steps, "no reduction step was reported"
    assert steps[-1][1] == 1
    assert [size for _, size in steps] == sorted((size for _, size in steps), reverse=True)
    assert {phase for phase, _ in steps} <= {"subset", "complement"}


def test_ddmin_does_not_propose_the_empty_subset() -> None:
    """Documented behaviour the hierarchical driver has to work around, not a bug.

    ddmin's loop stops once one element is left, so a group whose every member is
    irrelevant still keeps one survivor. reduce.hierarchical tests the empty subset once
    up front for exactly this reason.
    """
    tried: list[int] = []

    def test(subset: tuple[int, ...]) -> bool:
        tried.append(len(subset))
        return True  # everything "fails", so nothing is needed

    result = ddmin([1, 2, 3, 4], test)
    assert 0 not in tried
    assert len(result) == 1


@pytest.mark.parametrize("size", [1, 2, 3, 5, 8, 13, 21])
def test_terminates_and_keeps_the_culprit_at_many_sizes(size: int) -> None:
    culprit = size - 1
    result = ddmin(list(range(size)), lambda s: culprit in s)
    assert list(result) == [culprit]

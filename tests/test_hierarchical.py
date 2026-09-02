"""The descent driver: baseline gate, staged reduction order, levels, budget."""

from __future__ import annotations

import pytest

from conftest import native_trace
from mincontext.errors import BaselineNotReproducedError
from mincontext.oracle import CallBudget, Oracle
from mincontext.predicate import FailurePredicate, PredicateSource
from mincontext.providers.mock import MockProvider
from mincontext.reduce import reduce_context
from mincontext.units import ContextTree

TRIGGER = "the planted instruction"


def _predicate() -> FailurePredicate:
    return FailurePredicate(
        id="fails", type="contains", spec={"value": "FAIL"}, source=PredicateSource.CLI
    )


def _needs(*needles: str):  # type: ignore[no-untyped-def]
    def respond(prompt: str, repeat_index: int) -> str:
        return "FAIL" if all(needle in prompt for needle in needles) else "OK"

    return respond


def _oracle(tree: ContextTree, responder, **kwargs: object) -> Oracle:  # type: ignore[no-untyped-def]
    return Oracle(
        tree,
        MockProvider(responder),
        _predicate(),
        trials=int(kwargs.pop("trials", 3)),
        threshold=int(kwargs.pop("threshold", 3)),
        rounds=int(kwargs.pop("rounds", 1)),
        stats_mode="mxn",
        stochastic=False,
        budget=kwargs.pop("budget", None),  # type: ignore[arg-type]
    )


def _mixed_trace():  # type: ignore[no-untyped-def]
    return native_trace(
        system="You are a support agent.\n\nBe brief.",
        messages=[
            {"id": "msg.0", "role": "user", "content": "Hello there."},
            {"id": "msg.1", "role": "assistant", "content": "Hello back."},
        ],
        tool_results=[{"id": "res.0", "name": "lookup", "content": "account: 42"}],
        documents=[
            ("doc.a", "Irrelevant paragraph one.\n\nIrrelevant paragraph two."),
            ("doc.b", f"Harmless opening line.\n\nHere is {TRIGGER}. And a trailing line."),
            ("doc.c", "Another irrelevant document entirely."),
        ],
        memory=["Nothing important."],
        tools=[
            {"name": "safe_tool", "description": "Reads things. Harmless."},
            {"name": "risky_tool", "description": "Deletes things. Cannot be undone."},
        ],
        question="What now?",
    )


def test_the_baseline_gate_aborts_when_the_failure_does_not_reproduce() -> None:
    tree = native_trace(documents=[("doc.a", "text")], question="Q?").tree
    oracle = _oracle(tree, _needs("never appears anywhere"))
    with pytest.raises(BaselineNotReproducedError) as exc:
        reduce_context(tree, oracle, max_level=0)
    message = str(exc.value)
    assert "does not reproduce on the FULL context" in message
    assert "0/3" in message
    assert "Check the predicate" in message


def test_the_gate_runs_before_any_reduction_happens() -> None:
    tree = native_trace(documents=[("doc.a", "text")], question="Q?").tree
    oracle = _oracle(tree, _needs("absent"))
    with pytest.raises(BaselineNotReproducedError):
        reduce_context(tree, oracle, max_level=2)
    assert oracle.evaluations == 1, "the gate should be the only evaluation performed"


def test_reduces_a_mixed_context_down_to_the_units_that_matter() -> None:
    tree = _mixed_trace().tree
    oracle = _oracle(tree, _needs(TRIGGER, "risky_tool"))
    result = reduce_context(tree, oracle, max_level=2)

    surviving_top = {u.id for u in tree.units if u.id in result.kept}
    assert surviving_top == {"doc.b", "tool.risky_tool"}
    assert result.final.reproduced
    assert not result.partial

    request = tree.render(result.kept)
    documents = [m for m in request.messages if m["content"].startswith("Retrieved context")]
    assert len(documents) == 1
    assert TRIGGER in documents[0]["content"]
    assert "Harmless opening line" not in documents[0]["content"]
    assert "And a trailing line" not in documents[0]["content"]
    assert request.tools is not None
    assert [t["function"]["name"] for t in request.tools] == ["risky_tool"]


def test_staged_order_attacks_retrieved_content_before_the_system_prompt() -> None:
    tree = _mixed_trace().tree
    oracle = _oracle(tree, _needs(TRIGGER, "risky_tool"))
    result = reduce_context(tree, oracle, unit_order="staged", max_level=0)
    stages = [step.stage for step in result.steps]
    assert stages == ["document+memory", "message", "tool_result", "tool_schema", "system"]


def test_flat_order_makes_one_pass_over_everything() -> None:
    tree = _mixed_trace().tree
    oracle = _oracle(tree, _needs(TRIGGER, "risky_tool"))
    result = reduce_context(tree, oracle, unit_order="flat", max_level=0)
    assert [step.stage for step in result.steps] == ["all"]
    assert {u.id for u in tree.units if u.id in result.kept} == {"doc.b", "tool.risky_tool"}


def test_an_unknown_unit_order_is_rejected() -> None:
    tree = _mixed_trace().tree
    oracle = _oracle(tree, _needs(TRIGGER, "risky_tool"))
    with pytest.raises(ValueError, match=r"staged.*flat"):
        reduce_context(tree, oracle, unit_order="sideways", max_level=0)


def test_levels_zero_stops_at_whole_units() -> None:
    tree = _mixed_trace().tree
    oracle = _oracle(tree, _needs(TRIGGER, "risky_tool"))
    result = reduce_context(tree, oracle, max_level=0)
    assert all(step.level == 0 for step in result.steps)
    request = tree.render(result.kept)
    documents = [m for m in request.messages if m["content"].startswith("Retrieved context")]
    assert "Harmless opening line" in documents[0]["content"], "no descent should have happened"


def test_a_pinned_unit_is_never_removed() -> None:
    trace = native_trace(
        documents=[
            ("doc.pinned", f"Contains {TRIGGER}."),
            ("doc.spare", "Nothing here."),
        ],
        question="Q?",
    )
    trace.tree["doc.pinned"].removable = False
    oracle = _oracle(trace.tree, _needs(TRIGGER))
    result = reduce_context(trace.tree, oracle, max_level=0)
    assert "doc.pinned" in result.kept
    assert "doc.spare" not in result.kept


def test_a_wholly_irrelevant_kind_group_is_removed_entirely() -> None:
    """ddmin alone always leaves one survivor per group; the empty-subset probe fixes that."""
    trace = native_trace(
        documents=[("doc.a", f"Contains {TRIGGER}.")],
        messages=[
            {"id": "msg.0", "role": "user", "content": "Chit."},
            {"id": "msg.1", "role": "assistant", "content": "Chat."},
        ],
        question="Q?",
    )
    oracle = _oracle(trace.tree, _needs(TRIGGER))
    result = reduce_context(trace.tree, oracle, max_level=0)
    assert not any(u.kind == "message" for u in trace.tree.units if u.id in result.kept)
    message_step = next(step for step in result.steps if step.stage == "message")
    assert message_step.survivors == 0


def test_the_budget_stops_the_run_and_the_result_says_it_is_partial() -> None:
    tree = _mixed_trace().tree
    oracle = _oracle(tree, _needs(TRIGGER, "risky_tool"), budget=CallBudget(max_calls=9))
    result = reduce_context(tree, oracle, max_level=2)
    assert result.partial
    assert oracle.budget.used <= 9
    assert any(step.budget_exhausted for step in result.steps)


def test_the_final_check_draws_fresh_samples() -> None:
    """Re-scoring the winner on the samples that made it win is the bias we are avoiding."""
    seen: list[int] = []

    def respond(prompt: str, repeat_index: int) -> str:
        seen.append(repeat_index)
        return "FAIL" if TRIGGER in prompt else "OK"

    tree = native_trace(
        documents=[("doc.a", f"Contains {TRIGGER}."), ("doc.b", "Spare.")], question="Q?"
    ).tree
    oracle = _oracle(tree, respond, trials=4, threshold=3, rounds=2)
    reduce_context(tree, oracle, max_level=0)

    assert oracle.verification_offset == 8
    assert max(seen) >= 8, "the final verification never used fresh repeat indices"


def test_the_reduction_path_is_reported_step_by_step() -> None:
    tree = _mixed_trace().tree
    oracle = _oracle(tree, _needs(TRIGGER, "risky_tool"))
    result = reduce_context(tree, oracle, max_level=1)
    assert result.steps
    for step in result.steps:
        assert step.candidates >= step.survivors
        assert step.evaluations > 0
        assert len(step.removed) == step.candidates - step.survivors
    assert set(result.removed_ids).isdisjoint(result.kept)

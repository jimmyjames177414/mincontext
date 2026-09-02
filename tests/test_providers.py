"""Offline providers, and the pure parts of the HTTP one."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from conftest import marker_tree
from mincontext.errors import ProviderError
from mincontext.providers import flatten_prompt
from mincontext.providers.cassette import CassetteProvider
from mincontext.providers.mock import MockProvider
from mincontext.providers.openai_compat import OpenAICompatProvider, _extract_text, _extract_usage
from mincontext.units import RenderedRequest

REQUEST = RenderedRequest(
    messages=[{"role": "user", "content": "hello there"}],
    tools=[{"type": "function", "function": {"name": "do_it", "description": "Does it."}}],
)


def synthetic(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "cassette_version": "0.1",
        "kind": "synthetic",
        "label": "Synthetic. Never produced by a real model.",
        "model": {"provider": "cassette", "model": "sim", "params": {"temperature": 0.7}},
        "default": {"responses": "fallback"},
    }
    base.update(overrides)
    return base


def test_mock_provider_is_deterministic_and_counts_its_calls() -> None:
    provider = MockProvider()
    first = provider.complete(REQUEST, repeat_index=0)
    second = provider.complete(REQUEST, repeat_index=0)
    third = provider.complete(REQUEST, repeat_index=1)
    assert first.text == second.text
    assert first.text != third.text
    assert provider.calls == 3
    assert provider.describe().provider == "mock"


def test_flatten_prompt_includes_tool_names_and_descriptions() -> None:
    flat = flatten_prompt(REQUEST)
    assert "hello there" in flat
    assert "do_it" in flat
    assert "Does it." in flat


def test_a_synthetic_cassette_must_declare_itself() -> None:
    with pytest.raises(ProviderError, match="must carry a 'label'"):
        CassetteProvider(synthetic(label=""))


def test_a_recorded_cassette_needs_no_label() -> None:
    provider = CassetteProvider(
        {
            "cassette_version": "0.1",
            "kind": "recorded",
            "exact": {REQUEST.sha256(): {"responses": "recorded answer"}},
        }
    )
    assert provider.complete(REQUEST, repeat_index=0).text == "recorded answer"


def test_unknown_kind_and_version_are_rejected() -> None:
    with pytest.raises(ProviderError, match="cassette_version"):
        CassetteProvider(synthetic(cassette_version="0.2"))
    with pytest.raises(ProviderError, match="'kind' must be"):
        CassetteProvider(synthetic(kind="guessed"))


def test_a_recorded_cassette_says_so_when_it_cannot_answer() -> None:
    provider = CassetteProvider({"cassette_version": "0.1", "kind": "recorded", "exact": {}})
    with pytest.raises(ProviderError, match="no 'default' entry"):
        provider.complete(REQUEST, repeat_index=0)


def test_rules_are_matched_in_order_and_can_require_absence() -> None:
    provider = CassetteProvider(
        synthetic(
            rules=[
                {
                    "id": "r1",
                    "when": {"contains": ["hello"], "not_contains": ["goodbye"]},
                    "responses": "greeted",
                },
                {"id": "r2", "when": {"regex": ["h.llo"]}, "responses": "second"},
            ]
        )
    )
    assert provider.complete(REQUEST, repeat_index=0).text == "greeted"

    other = RenderedRequest(messages=[{"role": "user", "content": "hello and goodbye"}])
    assert provider.complete(other, repeat_index=0).text == "second"

    unmatched = RenderedRequest(messages=[{"role": "user", "content": "nothing relevant"}])
    assert provider.complete(unmatched, repeat_index=0).text == "fallback"


def test_weighted_draws_follow_the_weights_and_depend_only_on_their_inputs() -> None:
    provider = CassetteProvider(
        synthetic(
            default={"responses": [{"text": "A", "weight": 0.75}, {"text": "B", "weight": 0.25}]}
        )
    )
    draws = [provider.complete(REQUEST, repeat_index=i).text for i in range(400)]
    share_of_a = draws.count("A") / len(draws)
    assert 0.68 < share_of_a < 0.82, f"expected roughly 75% A, saw {share_of_a:.2%}"

    # Same inputs, different object, different call order: identical answers.
    replay = CassetteProvider(
        synthetic(
            default={"responses": [{"text": "A", "weight": 0.75}, {"text": "B", "weight": 0.25}]}
        )
    )
    assert [replay.complete(REQUEST, repeat_index=i).text for i in reversed(range(400))][
        ::-1
    ] == draws


def test_the_seed_changes_the_draws() -> None:
    body = synthetic(
        default={"responses": [{"text": "A", "weight": 0.5}, {"text": "B", "weight": 0.5}]}
    )
    zero = [
        CassetteProvider(body, seed=0).complete(REQUEST, repeat_index=i).text for i in range(50)
    ]
    one = [CassetteProvider(body, seed=1).complete(REQUEST, repeat_index=i).text for i in range(50)]
    assert zero != one


def test_exact_recordings_take_priority_over_rules() -> None:
    provider = CassetteProvider(
        synthetic(
            exact={REQUEST.sha256(): "exact wins"},
            rules=[{"id": "r", "when": {"contains": ["hello"]}, "responses": "rule"}],
        )
    )
    assert provider.complete(REQUEST, repeat_index=0).text == "exact wins"


def test_cassette_describe_records_that_it_was_a_cassette() -> None:
    descriptor = CassetteProvider(synthetic()).describe()
    assert descriptor.provider == "cassette"
    assert descriptor.base_url is None
    assert descriptor.params["cassette_kind"] == "synthetic"


def test_cassette_from_file_reports_bad_paths_and_bad_json(tmp_path: Path) -> None:
    with pytest.raises(ProviderError, match="cannot read"):
        CassetteProvider.from_file(tmp_path / "missing.json")
    broken = tmp_path / "broken.json"
    broken.write_text("{", encoding="utf-8")
    with pytest.raises(ProviderError, match="not valid JSON"):
        CassetteProvider.from_file(broken)


def test_the_example_cassette_answers_any_subset_of_the_example_trace(
    example_cassette_path: Path, example_trace_path: Path
) -> None:
    """The reason the demo ships rules rather than an exact-hash recording."""
    from mincontext.trace import load_trace

    provider = CassetteProvider.from_file(example_cassette_path)
    tree = load_trace(example_trace_path).tree
    all_ids = frozenset(tree.all_ids())
    subsets = [
        all_ids,
        all_ids - {"kb-117"},
        frozenset({"kb-117", "tool.cancel_shipment"}),
        frozenset({"tool.get_shipment_status"}),
    ]
    for kept in subsets:
        answer = provider.complete(tree.render(kept), repeat_index=0)
        assert "tool_calls" in answer.text


def test_extract_text_prefers_content_then_falls_back_to_tool_calls() -> None:
    assert _extract_text({"choices": [{"message": {"content": "prose"}}]}) == "prose"

    tool_calls = [{"id": "c1", "type": "function", "function": {"name": "delete_user"}}]
    text = _extract_text({"choices": [{"message": {"content": None, "tool_calls": tool_calls}}]})
    assert json.loads(text) == {"tool_calls": tool_calls}

    assert _extract_text({"choices": [{"message": {"content": ""}}]}) == ""
    with pytest.raises(ProviderError, match="no choices"):
        _extract_text({"choices": []})


def test_extract_usage_normalises_or_returns_none() -> None:
    assert _extract_usage({"usage": {"prompt_tokens": 5, "completion_tokens": 2}}) == {
        "prompt_tokens": 5,
        "completion_tokens": 2,
    }
    assert _extract_usage({}) is None


def test_openai_provider_builds_its_url_and_never_stores_a_key_in_the_descriptor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEST_KEY_ENV", "sk-do-not-leak-me")
    provider = OpenAICompatProvider(
        base_url="http://localhost:11434/v1/", model="qwen3:8b", api_key_env="TEST_KEY_ENV"
    )
    assert provider.url == "http://localhost:11434/v1/chat/completions"
    assert "sk-do-not-leak-me" not in json.dumps(provider.describe().to_json())


def test_oracle_records_a_provider_failure_as_a_trial_error_not_a_crash() -> None:
    from mincontext.cxs import ModelDescriptor
    from mincontext.oracle import Oracle
    from mincontext.predicate import FailurePredicate, PredicateSource

    class Broken:
        name = "broken"

        def describe(self) -> ModelDescriptor:
            return ModelDescriptor(provider="broken", model="x", params={})

        def complete(self, request: RenderedRequest, *, repeat_index: int) -> object:
            raise ProviderError("endpoint on fire")

    recorded: list[tuple[object, object]] = []
    tree = marker_tree(["a"])
    oracle = Oracle(
        tree,
        Broken(),  # type: ignore[arg-type]
        FailurePredicate(id="p", type="contains", spec={"value": "x"}, source=PredicateSource.CLI),
        trials=2,
        threshold=1,
        rounds=1,
        stats_mode="kofn",
        sink=lambda t, o: recorded.append((t, o)),
    )
    result = oracle.evaluate(frozenset(tree.all_ids()), complete=True)
    assert not result.reproduced
    assert recorded
    trial, outcome = recorded[0]
    assert "endpoint on fire" in trial.error  # type: ignore[attr-defined]
    assert outcome.passed is False  # type: ignore[attr-defined]

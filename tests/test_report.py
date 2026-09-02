"""Reporting: honest determinism, readable selectors, and warnings that fire."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from conftest import native_trace
from mincontext.cxs import ModelDescriptor, Outcome, Trial, new_ulid, utc_now
from mincontext.report import (
    ResultsWriter,
    maximal_removed,
    measure,
    observe_determinism,
    render_report_md,
)


def test_determinism_is_only_claimed_when_outputs_were_actually_identical() -> None:
    assert observe_determinism(["same", "same", "same"], {"temperature": 0.0}) == "deterministic"
    assert observe_determinism(["same", "different"], {"temperature": 0.0}) == "stochastic"
    assert observe_determinism(["same", "same"], {"temperature": 0.7}) == "stochastic"
    assert observe_determinism(["same", "same"], {}) == "stochastic"


def test_a_single_observation_is_never_enough_for_a_determinism_claim() -> None:
    assert observe_determinism(["only one"], {"temperature": 0.0}) == "stochastic"
    assert observe_determinism([], {"temperature": 0.0}) == "stochastic"


def test_selectors_list_the_outermost_removal_not_every_descendant() -> None:
    trace = native_trace(
        documents=[("doc.a", "One. Two. Three."), ("doc.b", "Kept.")], question="Q?"
    )
    tree = trace.tree
    removed = frozenset({"doc.a", "doc.a.s0", "doc.a.s1", "doc.a.s2"})
    assert maximal_removed(tree, removed) == ["doc.a"]

    partial = frozenset({"doc.a.s1"})
    assert maximal_removed(tree, partial) == ["doc.a.s1"]


def test_measure_counts_by_kind_and_estimates_the_rendered_request() -> None:
    trace = native_trace(
        documents=[("doc.a", "A body."), ("doc.b", "B body.")],
        messages=[{"id": "msg.0", "role": "user", "content": "Hi."}],
        memory=["remembered"],
        tools=[{"name": "t", "description": "does t"}],
        tool_results=[{"id": "r", "name": "t", "content": "out"}],
        question="Q?",
    )
    tree = trace.tree
    everything = measure(tree, frozenset(tree.all_ids()))
    assert (everything.documents, everything.messages, everything.memory) == (2, 1, 1)
    assert (everything.tool_schemas, everything.tool_results) == (1, 1)

    fewer = measure(tree, frozenset({"doc.a"}))
    assert fewer.documents == 1
    assert fewer.token_estimate < everything.token_estimate


def test_results_writer_appends_and_never_rewrites(tmp_path: Path) -> None:
    model = ModelDescriptor(provider="mock", model="m", params={})

    def write(directory: Path, count: int, start: int) -> None:
        with ResultsWriter(directory) as writer:
            for i in range(count):
                trial_id = f"trial-{start + i}"
                writer.record(
                    Trial(
                        trial_id=trial_id,
                        experiment_id="exp",
                        intervention_id="noop",
                        item_id="item",
                        repeat_index=start + i,
                        model=model,
                        prompt_sha256="0" * 64,
                        response_text="text",
                        cached=False,
                        observed_at=utc_now(),
                    ),
                    Outcome(trial_id=trial_id, scorer="s:v1", score=1.0, passed=True),
                )

    write(tmp_path, 2, 0)
    write(tmp_path, 2, 2)

    lines = (tmp_path / "trials.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4, "a second run must append, not truncate"
    assert [json.loads(line)["trial_id"] for line in lines] == [f"trial-{i}" for i in range(4)]
    assert len((tmp_path / "outcomes.jsonl").read_text(encoding="utf-8").splitlines()) == 4


def test_report_md_renders_the_numbers_and_the_warnings(demo_run: dict[str, Any]) -> None:
    markdown = (demo_run["results"] / "report.md").read_text(encoding="utf-8")
    assert "# MinContext run" in markdown
    assert "95% CI" in markdown
    assert "4-characters-per-token heuristic, not a tokenizer" in markdown
    assert "## Reduction path" in markdown
    assert "> **Warning.**" not in markdown, "the clean demo should raise no warnings"


def test_report_md_surfaces_a_warning_when_there_is_one(demo_run: dict[str, Any]) -> None:
    report = json.loads(json.dumps(demo_run["report"]))
    report["warnings"] = ["PARTIAL: the call budget ran out."]
    markdown = render_report_md(report)
    assert "> **Warning.** PARTIAL: the call budget ran out." in markdown


def test_ulids_sort_by_time_and_are_the_right_shape() -> None:
    early = new_ulid(now_ms=1_000_000, randomness=0)
    later = new_ulid(now_ms=2_000_000, randomness=0)
    assert len(early) == 26
    assert early < later
    assert set(early) <= set("0123456789ABCDEFGHJKMNPQRSTVWXYZ")


def test_utc_now_is_an_rfc3339_zulu_timestamp() -> None:
    stamp = utc_now()
    assert stamp.endswith("Z")
    assert "+" not in stamp
    assert len(stamp) == 20


@pytest.mark.parametrize("field", ["baseline", "final", "sizes", "steps", "budget", "flakiness"])
def test_the_report_has_the_sections_the_readme_quotes(
    demo_run: dict[str, Any], field: str
) -> None:
    assert field in demo_run["report"]

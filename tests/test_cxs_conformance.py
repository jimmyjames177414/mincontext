"""CXS v0.1 conformance, asserted against the vendored schemas on a real run.

CXS says conformance is a claim about files and that no project may claim it without a test
that validates its own demo output. This is that test. It validates the offline demo's
``manifest.json``, every line of ``trials.jsonl`` and ``outcomes.jsonl``, and
``interventions.json``, against ``schemas/`` in this repository.

The registry is built from the local files, so validation never touches the network: the
schema ``$id``s are URNs, deliberately not fetchable.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator
from referencing import Registry, Resource

from conftest import EXAMPLE_DIR, SCHEMA_DIR

REQUIRED_TOP_LEVEL_FILES = (
    "manifest.json",
    "interventions.json",
    "trials.jsonl",
    "outcomes.jsonl",
    "report.json",
    "report.md",
)


@pytest.fixture(scope="module")
def registry() -> Registry[Any]:
    resources = []
    for path in sorted(SCHEMA_DIR.rglob("*.schema.json")):
        schema = json.loads(path.read_text(encoding="utf-8"))
        resources.append((schema["$id"], Resource.from_contents(schema)))
    return Registry().with_resources(resources)


def validator_for(name: str, registry: Registry[Any]) -> Draft202012Validator:
    schema = json.loads((SCHEMA_DIR / "cxs" / f"{name}.schema.json").read_text(encoding="utf-8"))
    return Draft202012Validator(schema, registry=registry)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_every_vendored_schema_is_itself_valid(registry: Registry[Any]) -> None:
    for path in sorted(SCHEMA_DIR.rglob("*.schema.json")):
        schema = json.loads(path.read_text(encoding="utf-8"))
        Draft202012Validator.check_schema(schema)
        assert schema["$id"].startswith(("urn:cxs:", "urn:mincontext:"))


def test_the_results_directory_has_the_layout_the_spec_prescribes(
    demo_run: dict[str, Any],
) -> None:
    results = demo_run["results"]
    for name in REQUIRED_TOP_LEVEL_FILES:
        assert (results / name).is_file(), f"{name} is missing from the results directory"


def test_the_manifest_validates(demo_run: dict[str, Any], registry: Registry[Any]) -> None:
    manifest = json.loads((demo_run["results"] / "manifest.json").read_text(encoding="utf-8"))
    validator_for("run-manifest", registry).validate(manifest)
    assert manifest["cxs_version"] == "0.1"
    assert manifest["tool"]["name"] == "mincontext"


def test_the_manifest_carries_the_mandatory_noop_control_arm(demo_run: dict[str, Any]) -> None:
    manifest = json.loads((demo_run["results"] / "manifest.json").read_text(encoding="utf-8"))
    kinds = [i["kind"] for i in manifest["interventions"]]
    assert "noop" in kinds, "an experiment reporting an effect must report its control arm"


def test_determinism_is_not_claimed_without_evidence(demo_run: dict[str, Any]) -> None:
    """The demo's simulated model is stochastic, so the manifest must say so."""
    manifest = json.loads((demo_run["results"] / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["determinism"] == "stochastic"


def test_every_trial_validates(demo_run: dict[str, Any], registry: Registry[Any]) -> None:
    trials = read_jsonl(demo_run["results"] / "trials.jsonl")
    assert trials, "the demo produced no trials"
    validator = validator_for("trial", registry)
    for trial in trials:
        validator.validate(trial)


def test_every_outcome_validates(demo_run: dict[str, Any], registry: Registry[Any]) -> None:
    outcomes = read_jsonl(demo_run["results"] / "outcomes.jsonl")
    assert outcomes
    validator = validator_for("outcome", registry)
    for outcome in outcomes:
        validator.validate(outcome)


def test_every_intervention_validates(demo_run: dict[str, Any], registry: Registry[Any]) -> None:
    interventions = json.loads(
        (demo_run["results"] / "interventions.json").read_text(encoding="utf-8")
    )
    assert interventions
    validator = validator_for("intervention", registry)
    for intervention in interventions:
        validator.validate(intervention)


def test_the_predicate_validates_as_a_cxs_failure_predicate(
    demo_run: dict[str, Any], registry: Registry[Any]
) -> None:
    predicate = json.loads((demo_run["package"] / "predicate.json").read_text(encoding="utf-8"))
    validator_for("failure-predicate", registry).validate(predicate)


def test_trials_and_outcomes_line_up_one_to_one(demo_run: dict[str, Any]) -> None:
    trials = read_jsonl(demo_run["results"] / "trials.jsonl")
    outcomes = read_jsonl(demo_run["results"] / "outcomes.jsonl")
    assert len(trials) == len(outcomes)
    assert [t["trial_id"] for t in trials] == [o["trial_id"] for o in outcomes]
    assert len({t["trial_id"] for t in trials}) == len(trials), "trial ids must be unique"


def test_every_trial_references_an_intervention_that_was_written_down(
    demo_run: dict[str, Any],
) -> None:
    trials = read_jsonl(demo_run["results"] / "trials.jsonl")
    interventions = json.loads(
        (demo_run["results"] / "interventions.json").read_text(encoding="utf-8")
    )
    known = {i["id"] for i in interventions}
    referenced = {t["intervention_id"] for t in trials}
    assert referenced <= known, f"dangling intervention ids: {sorted(referenced - known)}"


def test_show_json_emits_valid_cxs_context_units(registry: Registry[Any]) -> None:
    """`mincontext show --json` is the one place ContextUnits leave the process.

    Nothing else validated them, so the vendored context-unit schema is the authority on
    which `kind` values are legal rather than a constant in the code that could drift.
    """
    import io

    from mincontext.cli import main

    stream = io.StringIO()
    assert (
        main(["show", str(EXAMPLE_DIR / "trace.json"), "--levels", "2", "--json"], out=stream) == 0
    )
    units = json.loads(stream.getvalue())["units"]
    assert len(units) > 100, "the example should decompose into plenty of units"

    validator = validator_for("context-unit", registry)
    kinds = set()
    for unit in units:
        validator.validate(unit)
        kinds.add(unit["kind"])
    assert {"system", "message", "document", "tool_schema", "tool_result", "memory"} <= kinds
    assert {"paragraph", "sentence"} <= kinds


def test_the_example_trace_validates_against_its_own_schema(
    example_trace_path: Path, registry: Registry[Any]
) -> None:
    schema = json.loads((SCHEMA_DIR / "mincontext-trace.schema.json").read_text(encoding="utf-8"))
    trace = json.loads(example_trace_path.read_text(encoding="utf-8"))
    Draft202012Validator(schema, registry=registry).validate(trace)


def test_totals_and_cache_counters_are_internally_consistent(demo_run: dict[str, Any]) -> None:
    manifest = json.loads((demo_run["results"] / "manifest.json").read_text(encoding="utf-8"))
    trials = read_jsonl(demo_run["results"] / "trials.jsonl")
    cached = sum(1 for t in trials if t["cached"])
    fresh = len(trials) - cached
    assert manifest["totals"]["model_calls"] == fresh
    assert manifest["cache"]["hits"] == cached

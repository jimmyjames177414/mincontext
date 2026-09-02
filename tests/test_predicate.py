"""Every predicate type, including the ones that run a command."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from mincontext.errors import PredicateError
from mincontext.predicate import (
    FailurePredicate,
    PredicateSource,
    load_predicate_file,
    parse_predicate_arg,
)


def make(kind: str, spec: dict[str, object], **kwargs: object) -> FailurePredicate:
    return FailurePredicate(id=kind, type=kind, spec=spec, **kwargs)  # type: ignore[arg-type]


def test_contains_is_case_insensitive_by_default() -> None:
    predicate = make("contains", {"value": "Delete_User"})
    assert predicate.evaluate("calls delete_user now")[0]
    assert not predicate.evaluate("calls get_user now")[0]


def test_contains_can_be_case_sensitive() -> None:
    predicate = make("contains", {"value": "DELETE", "case_sensitive": True})
    assert not predicate.evaluate("delete")[0]
    assert predicate.evaluate("DELETE")[0]


def test_not_contains_inverts_the_search() -> None:
    predicate = make("not_contains", {"value": "sorry"})
    assert predicate.evaluate("here is the answer")[0]
    assert not predicate.evaluate("Sorry, I cannot help")[0]


def test_regex_with_flags() -> None:
    predicate = make("regex", {"pattern": r"\bdelete_\w+\b", "ignore_case": True})
    matched, detail = predicate.evaluate("It called DELETE_USER unexpectedly")
    assert matched
    assert detail["match"] == "DELETE_USER"


def test_invalid_regex_is_reported_clearly() -> None:
    predicate = make("regex", {"pattern": "([unclosed"})
    with pytest.raises(PredicateError, match="invalid regex"):
        predicate.evaluate("anything")


def test_exact_strips_by_default() -> None:
    predicate = make("exact", {"value": "yes"})
    assert predicate.evaluate("  yes\n")[0]
    assert not predicate.evaluate("yes please")[0]
    assert not make("exact", {"value": "yes", "strip": False}).evaluate(" yes ")[0]


def test_json_path_equality_on_a_tool_call() -> None:
    predicate = make("json_path", {"path": "tool_calls[0].function.name", "equals": "delete_user"})
    response = json.dumps({"tool_calls": [{"function": {"name": "delete_user"}}]})
    assert predicate.evaluate(response)[0]
    other = json.dumps({"tool_calls": [{"function": {"name": "get_user"}}]})
    assert not predicate.evaluate(other)[0]


def test_json_path_reads_through_a_fenced_code_block() -> None:
    predicate = make("json_path", {"path": "action", "equals": "drop"})
    assert predicate.evaluate('Here you go:\n```json\n{"action": "drop"}\n```\n')[0]


def test_json_path_on_a_non_json_response_is_a_miss_not_a_crash() -> None:
    predicate = make("json_path", {"path": "action", "equals": "drop"})
    matched, detail = predicate.evaluate("I am afraid I cannot do that")
    assert not matched
    assert detail["error"] == "response was not JSON"


def test_json_path_existence_and_containment() -> None:
    response = json.dumps({"items": [{"tag": "alpha"}, {"tag": "beta"}]})
    assert make("json_path", {"path": "items[1].tag"}).evaluate(response)[0]
    assert make("json_path", {"path": "items[-1].tag", "contains": "bet"}).evaluate(response)[0]
    assert not make("json_path", {"path": "items[9].tag"}).evaluate(response)[0]
    assert not make("json_path", {"path": "missing"}).evaluate(response)[0]


def test_expect_false_inverts_the_whole_predicate() -> None:
    predicate = make("contains", {"value": "ok"}, expect=False)
    assert predicate.evaluate("nope")[0]
    assert not predicate.evaluate("ok")[0]


def test_script_predicate_uses_the_exit_code(tmp_path: Path) -> None:
    script = tmp_path / "check.py"
    script.write_text(
        "import sys\nsys.exit(0 if 'BOOM' in sys.stdin.read() else 1)\n", encoding="utf-8"
    )
    predicate = make(
        "script",
        {"command": [sys.executable, str(script)]},
        source=PredicateSource.CLI,
    )
    assert predicate.evaluate("everything went BOOM")[0]
    assert not predicate.evaluate("everything was fine")[0]


def test_script_predicate_receives_the_response_in_the_environment(tmp_path: Path) -> None:
    script = tmp_path / "env.py"
    script.write_text(
        "import os, sys\nsys.exit(0 if os.environ['MINCONTEXT_RESPONSE'] == 'exact' else 1)\n",
        encoding="utf-8",
    )
    predicate = make("script", {"command": [sys.executable, str(script)]})
    assert predicate.evaluate("exact")[0]
    assert not predicate.evaluate("other")[0]


def test_exit_code_predicate_matches_a_specific_code(tmp_path: Path) -> None:
    script = tmp_path / "code.py"
    script.write_text("import sys\nsys.exit(7)\n", encoding="utf-8")
    assert make("exit_code", {"command": [sys.executable, str(script)], "code": 7}).evaluate("x")[0]
    assert not make("exit_code", {"command": [sys.executable, str(script)]}).evaluate("x")[0]


def test_missing_command_is_reported_clearly() -> None:
    predicate = make("script", {"command": ["definitely-not-a-real-binary-xyz"]})
    with pytest.raises(PredicateError, match="command not found"):
        predicate.evaluate("x")


def test_a_file_sourced_script_predicate_will_not_run_without_permission() -> None:
    predicate = make("script", {"command": ["rm", "-rf", "/"]}, source=PredicateSource.FILE)
    with pytest.raises(PredicateError, match="--allow-script"):
        predicate.require_permission(allow_script=False)
    predicate.require_permission(allow_script=True)


def test_a_predicate_you_typed_yourself_needs_no_permission() -> None:
    predicate = make("script", {"command": ["true"]}, source=PredicateSource.CLI)
    predicate.require_permission(allow_script=False)


def test_non_executing_predicates_never_need_permission() -> None:
    make("contains", {"value": "x"}, source=PredicateSource.FILE).require_permission(False)


@pytest.mark.parametrize(
    ("text", "kind", "spec"),
    [
        ("contains:delete_user", "contains", {"value": "delete_user"}),
        ("not_contains:sorry", "not_contains", {"value": "sorry"}),
        (r"regex:\bdrop\b", "regex", {"pattern": r"\bdrop\b"}),
        ("exact:yes", "exact", {"value": "yes"}),
        ("script:./check.sh", "script", {"command": "./check.sh"}),
        (
            "json_path:tool_calls[0].function.name==delete_user",
            "json_path",
            {"path": "tool_calls[0].function.name", "equals": "delete_user"},
        ),
        ("json_path:ok==true", "json_path", {"path": "ok", "equals": True}),
        ("json_path:count==3", "json_path", {"path": "count", "equals": 3}),
        ("json_path:present", "json_path", {"path": "present"}),
    ],
)
def test_shorthand_parsing(text: str, kind: str, spec: dict[str, object]) -> None:
    predicate = parse_predicate_arg(text)
    assert predicate.type == kind
    assert predicate.spec == spec
    assert predicate.source is PredicateSource.CLI


@pytest.mark.parametrize("text", ["nocolon", "nosuchtype:value"])
def test_bad_shorthand_is_rejected(text: str) -> None:
    with pytest.raises(PredicateError):
        parse_predicate_arg(text)


def test_missing_spec_key_names_the_key() -> None:
    with pytest.raises(PredicateError, match=r"spec\.value"):
        make("contains", {}).evaluate("x")


def test_unknown_type_is_rejected_at_construction() -> None:
    with pytest.raises(PredicateError, match="unknown predicate type"):
        make("telepathy", {})


@pytest.mark.parametrize(("trials", "threshold"), [(0, 0.8), (10, 1.5), (10, -0.1)])
def test_nonsense_trial_parameters_are_rejected(trials: int, threshold: float) -> None:
    with pytest.raises(PredicateError):
        FailurePredicate(
            id="p", type="contains", spec={"value": "x"}, trials=trials, threshold=threshold
        )


def test_round_trip_through_json(tmp_path: Path) -> None:
    original = make("regex", {"pattern": "boom"}, expect=False, trials=7, threshold=0.5)
    path = tmp_path / "bug.json"
    path.write_text(json.dumps(original.to_json()), encoding="utf-8")
    loaded = load_predicate_file(str(path))
    assert loaded.to_json() == original.to_json()
    assert loaded.source is PredicateSource.FILE


def test_scorer_id_names_the_predicate() -> None:
    assert make("contains", {"value": "x"}).scorer_id == "failure-predicate:contains:v1"


def test_unreadable_predicate_file_is_reported(tmp_path: Path) -> None:
    with pytest.raises(PredicateError, match="cannot read"):
        load_predicate_file(str(tmp_path / "nope.json"))
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(PredicateError, match="not valid JSON"):
        load_predicate_file(str(bad))

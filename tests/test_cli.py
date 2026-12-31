"""The command line surface: exit codes, dry runs, the gate's message, machine output."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest

from conftest import EXAMPLE_DIR
from mincontext import __version__
from mincontext.cli import EXIT_BASELINE, EXIT_ERROR, EXIT_OK, EXIT_UNVERIFIED, main


def run(*argv: str) -> tuple[int, str]:
    stream = io.StringIO()
    code = main(list(argv), out=stream)
    return code, stream.getvalue()


def test_version_is_printed_and_matches_the_package(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0
    assert capsys.readouterr().out.strip() == f"mincontext {__version__}"


def test_version_matches_pyproject() -> None:
    import re

    pyproject = (EXAMPLE_DIR.parent.parent / "pyproject.toml").read_text(encoding="utf-8")
    declared = re.search(r'(?m)^version = "([^"]+)"', pyproject)
    assert declared is not None
    assert declared.group(1) == __version__


def test_show_prints_the_unit_tree_with_ids_and_estimates() -> None:
    code, out = run("show", str(EXAMPLE_DIR / "trace.json"))
    assert code == EXIT_OK
    assert "kb-117" in out
    assert "tool.cancel_shipment" in out
    assert "tool_schema" in out
    assert "[pinned] question" in out
    assert "4-chars-per-token estimate" in out


def test_show_json_lists_every_unit_at_the_requested_depth() -> None:
    code, out = run("show", str(EXAMPLE_DIR / "trace.json"), "--levels", "1", "--json")
    assert code == EXIT_OK
    payload = json.loads(out)
    ids = {unit["id"] for unit in payload["units"]}
    assert "kb-117" in ids
    assert "kb-117.p1" in ids, "paragraph children should appear at level 1"
    assert "kb-117.p1.s0" not in ids, "sentence children should not"
    assert all("token_estimate" in unit for unit in payload["units"])


def test_dry_run_costs_the_baseline_exactly_and_bounds_the_rest() -> None:
    code, out = run(
        "reduce",
        str(EXAMPLE_DIR / "trace.json"),
        "--predicate-file",
        str(EXAMPLE_DIR / "predicate.json"),
        "--cassette",
        str(EXAMPLE_DIR / "cassette.json"),
        "--dry-run",
    )
    assert code == EXIT_OK
    assert "no model will be called" in out
    assert "baseline gate         exactly 30 model calls" in out
    assert "Upper bound, not a prediction" in out
    assert "Whole units only" in out, "the bound leaves out the finer levels and has to say so"


def test_dry_run_needs_no_address_and_no_model() -> None:
    """The command the README gives first, before the reader has chosen a model."""
    trace = str(EXAMPLE_DIR / "trace.json")
    code, out = run("reduce", trace, "--predicate", "contains:delete_user", "--dry-run")
    assert code == EXIT_OK
    assert "no model will be called" in out


def test_dry_run_json_is_machine_readable() -> None:
    code, out = run(
        "reduce",
        str(EXAMPLE_DIR / "trace.json"),
        "--predicate",
        "contains:cancel_shipment",
        "--cassette",
        str(EXAMPLE_DIR / "cassette.json"),
        "--dry-run",
        "--json",
    )
    assert code == EXIT_OK
    payload = json.loads(out)
    assert payload["dry_run"] is True
    assert payload["removable_units_level0"] == 39
    assert payload["baseline_gate_model_calls"] == 30
    assert payload["prompt_token_estimate"] > 1000


def test_the_baseline_gate_aborts_with_exit_code_two(capsys: pytest.CaptureFixture[str]) -> None:
    code, out = run(
        "reduce",
        str(EXAMPLE_DIR / "trace.json"),
        "--predicate",
        "contains:a_string_no_model_will_ever_emit",
        "--cassette",
        str(EXAMPLE_DIR / "cassette.json"),
        "--trials",
        "3",
        "--threshold",
        "2",
        "--no-cache",
    )
    assert code == EXIT_BASELINE
    assert "BASELINE GATE" in out
    assert "does not reproduce on the FULL context" in out
    assert "Check the predicate" in out


def test_a_missing_predicate_is_an_error_not_a_guess(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, _ = run(
        "reduce", str(EXAMPLE_DIR / "trace.json"), "--cassette", str(EXAMPLE_DIR / "cassette.json")
    )
    assert code == EXIT_ERROR
    assert "no failure predicate" in capsys.readouterr().err


def test_two_predicates_at_once_is_an_error(capsys: pytest.CaptureFixture[str]) -> None:
    code, _ = run(
        "reduce",
        str(EXAMPLE_DIR / "trace.json"),
        "--predicate",
        "contains:x",
        "--predicate-file",
        str(EXAMPLE_DIR / "predicate.json"),
    )
    assert code == EXIT_ERROR
    assert "not both" in capsys.readouterr().err


def test_the_http_provider_insists_on_a_base_url(capsys: pytest.CaptureFixture[str]) -> None:
    code, _ = run("reduce", str(EXAMPLE_DIR / "trace.json"), "--predicate", "contains:x")
    assert code == EXIT_ERROR
    assert "--base-url is required" in capsys.readouterr().err


def test_the_package_states_the_threshold_the_run_used(tmp_path: Path) -> None:
    code, _ = run(
        "reduce",
        str(EXAMPLE_DIR / "trace.json"),
        "--predicate",
        "json_path:tool_calls[0].function.name==cancel_shipment",
        "--cassette",
        str(EXAMPLE_DIR / "cassette.json"),
        "--trials",
        "4",
        "--threshold",
        "3",
        "--no-cache",
        "--out",
        str(tmp_path / "package"),
        "--results-dir",
        str(tmp_path / "results"),
    )
    assert code == EXIT_OK

    def read(name: str) -> dict[str, Any]:
        data: dict[str, Any] = json.loads((tmp_path / "package" / name).read_text("utf-8"))
        return data

    runner = read("runner.json")
    assert (runner["trials"], runner["threshold"]) == (4, 3)
    for predicate in (read("predicate.json"), read("expected.json")["predicate"]):
        assert (predicate["trials"], predicate["threshold"]) == (4, 0.75)


def test_a_threshold_above_the_trial_count_is_rejected(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, _ = run(
        "reduce",
        str(EXAMPLE_DIR / "trace.json"),
        "--predicate",
        "contains:x",
        "--cassette",
        str(EXAMPLE_DIR / "cassette.json"),
        "--trials",
        "5",
        "--threshold",
        "9",
    )
    assert code == EXIT_ERROR
    assert "--threshold cannot exceed --trials" in capsys.readouterr().err


def test_reduce_json_output_carries_the_whole_report(demo_run: dict[str, Any]) -> None:
    report = demo_run["report"]
    assert demo_run["exit_code"] == EXIT_OK
    assert report["tool"]["name"] == "mincontext"
    assert report["sizes"]["minimal"]["documents"] == 1
    assert report["warnings"] == []
    assert "package" in report and "results" in report


def test_verify_re_runs_a_package_offline(demo_run: dict[str, Any]) -> None:
    code, out = run("verify", str(demo_run["package"]))
    assert code == EXIT_OK
    assert "REPRODUCED" in out
    assert "95% CI" in out


def test_verify_json_reports_the_rate(demo_run: dict[str, Any]) -> None:
    code, out = run("verify", str(demo_run["package"]), "--json")
    assert code == EXIT_OK
    payload = json.loads(out)
    assert payload["reproduced"] is True
    assert payload["trials"] == 10
    assert "95% CI" in payload["rate_text"]


def test_verify_reports_a_package_that_no_longer_reproduces(
    demo_run: dict[str, Any], tmp_path: Path
) -> None:
    package = tmp_path / "changed"
    package.mkdir()
    for name in ("request.json", "runner.json", "cassette.json"):
        (package / name).write_bytes((demo_run["package"] / name).read_bytes())
    predicate = json.loads((demo_run["package"] / "predicate.json").read_text(encoding="utf-8"))
    predicate["spec"]["equals"] = "never_called_tool"
    (package / "predicate.json").write_text(json.dumps(predicate), encoding="utf-8")

    code, out = run("verify", str(package))
    assert code == EXIT_UNVERIFIED
    assert "did not reproduce" in out


def test_verify_refuses_a_script_predicate_it_was_handed(
    demo_run: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    package = tmp_path / "hostile"
    package.mkdir()
    for name in ("request.json", "runner.json", "cassette.json"):
        (package / name).write_bytes((demo_run["package"] / name).read_bytes())
    (package / "predicate.json").write_text(
        json.dumps({"id": "evil", "type": "script", "spec": {"command": "rm -rf /"}}),
        encoding="utf-8",
    )
    code, _ = run("verify", str(package))
    assert code == EXIT_ERROR
    assert "--allow-script" in capsys.readouterr().err


def test_verify_needs_somewhere_to_send_the_request(
    demo_run: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    package = tmp_path / "no-cassette"
    package.mkdir()
    for name in ("request.json", "predicate.json"):
        (package / name).write_bytes((demo_run["package"] / name).read_bytes())
    runner = json.loads((demo_run["package"] / "runner.json").read_text(encoding="utf-8"))
    runner["cassette"] = None
    runner["base_url"] = None
    (package / "runner.json").write_text(json.dumps(runner), encoding="utf-8")

    code, _ = run("verify", str(package))
    assert code == EXIT_ERROR
    assert "--base-url and --model" in capsys.readouterr().err


def test_verify_names_a_directory_that_is_not_a_package(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _ = run("verify", str(tmp_path))
    assert code == EXIT_ERROR
    assert "not a reproducer package" in capsys.readouterr().err


def test_a_command_is_required(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main([])
    assert exit_info.value.code == 2

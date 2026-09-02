"""The reproducer package: a minimal AI failure someone else can actually run.

Observability tools record a failure and replay it for you. Reducers print a diff. Neither
hands a third party something they can execute. That gap is what this module fills.

    reproducer/
      README.md          what the bug is, how to run it, the rate with its interval
      manifest.json      CXS RunManifest, plus original vs minimal sizes
      request.json       the exact minimal request, machine truth
      runner.json        provider, model, params, trial parameters
      predicate.json     the exact FailurePredicate
      expected.json      sample failing outputs actually observed
      system.md          }
      prompt.md          } the same content, readable
      context/           }
      tools.json         }
      trials.jsonl       the verification trials behind the stated rate
      reproduce.py       standalone, standard library only
      cassette.json      only when the run used one

``reproduce.py`` importing nothing outside the standard library is a hard requirement, not an
aspiration: ``tests/test_package.py`` executes it in a subprocess under ``python -I -S``,
which strips ``site-packages`` entirely, so a stray third-party import fails the suite.
"""

from __future__ import annotations

import json
import shutil
from importlib import resources
from pathlib import Path
from typing import Any

from .cxs import ModelDescriptor
from .errors import MinContextError
from .predicate import FailurePredicate
from .stats import format_rate
from .units import ContextTree, RenderedRequest

PACKAGE_VERSION = "0.1"
TEMPLATE_NAME = "_reproduce_template.py"


def reproduce_script_source() -> str:
    """The verbatim text of the standalone runner, read from installed package data."""
    return resources.files("mincontext").joinpath(TEMPLATE_NAME).read_text(encoding="utf-8")


def _slug(text: str) -> str:
    keep = [c if c.isalnum() or c in "-_." else "-" for c in text]
    return "".join(keep).strip("-") or "unit"


def write_package(
    directory: str | Path,
    *,
    tree: ContextTree,
    kept: frozenset[str],
    request: RenderedRequest,
    predicate: FailurePredicate,
    model: ModelDescriptor,
    manifest: dict[str, Any],
    report: dict[str, Any],
    trials: list[dict[str, Any]],
    sample_failures: list[str],
    runner: dict[str, Any],
    cassette_source: str | Path | None = None,
) -> Path:
    """Write a complete reproducer package. Returns the directory it wrote."""
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    context_dir = out / "context"
    context_dir.mkdir(exist_ok=True)
    for stale in context_dir.glob("*.md"):
        stale.unlink()

    (out / "request.json").write_text(
        json.dumps(request.to_json(), indent=2) + "\n", encoding="utf-8"
    )
    (out / "predicate.json").write_text(
        json.dumps(predicate.to_json(), indent=2) + "\n", encoding="utf-8"
    )
    (out / "manifest.json").write_text(
        json.dumps({**manifest, "sizes": report["sizes"]}, indent=2) + "\n", encoding="utf-8"
    )
    (out / "expected.json").write_text(
        json.dumps(
            {
                "note": "Failing responses actually observed during verification.",
                "predicate": predicate.to_json(),
                "samples": sample_failures[:5],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (out / "trials.jsonl").write_text(
        "".join(json.dumps(t) + "\n" for t in trials), encoding="utf-8"
    )
    (out / "tools.json").write_text(
        json.dumps(request.tools or [], indent=2) + "\n", encoding="utf-8"
    )

    system_units = [u for u in tree.units if u.kind == "system" and u.id in kept]
    (out / "system.md").write_text(
        "".join(tree.text_of(u, kept) for u in system_units) or "(no system prompt survived)\n",
        encoding="utf-8",
    )
    (out / "prompt.md").write_text((tree.question or "") + "\n", encoding="utf-8")

    for unit in tree.units:
        if unit.id not in kept or unit.kind not in {"document", "memory", "tool_result"}:
            continue
        title = unit.title or unit.name or unit.id
        body = tree.text_of(unit, kept)
        (context_dir / f"{_slug(unit.id)}.md").write_text(
            f"# {title}\n\n_kind: {unit.kind}_\n\n{body}\n", encoding="utf-8"
        )

    if cassette_source is not None:
        shutil.copyfile(Path(cassette_source), out / "cassette.json")
        runner = {**runner, "cassette": "cassette.json"}

    (out / "runner.json").write_text(json.dumps(runner, indent=2) + "\n", encoding="utf-8")
    (out / "reproduce.py").write_text(reproduce_script_source(), encoding="utf-8")
    (out / "README.md").write_text(_package_readme(report, predicate, runner), encoding="utf-8")
    return out


def _minimality_caveat(report: dict[str, Any]) -> str:
    """State the minimality property this run actually has, not the strongest one available.

    ``--unit-order staged`` reduces one kind group at a time, so the result is 1-minimal
    within each group but not across them: a document that could have been dropped once a
    tool schema went first will still be here. Saying "1-minimal" flatly would be a slightly
    stronger claim than the default settings support.
    """
    if report.get("partial"):
        return (
            "- This reduction is **partial**: the call budget ran out before it finished, so "
            "it is the smallest context found so far rather than a minimal one."
        )
    if report["oracle"].get("unit_order") == "flat":
        return (
            "- The reduction is 1-minimal: no single remaining piece can be dropped without "
            "the failure going away. It is not necessarily the globally smallest failing "
            "context, which is a property of delta debugging rather than a defect."
        )
    return (
        "- The reduction is 1-minimal *within each unit kind*, which is what "
        "`--unit-order staged` (the default) gives you: documents were reduced with the tool "
        "schemas held fixed, and so on. `--unit-order flat` is stronger and costs more calls. "
        "Neither is the globally smallest failing context; that is a property of delta "
        "debugging rather than a defect."
    )


def _package_readme(
    report: dict[str, Any], predicate: FailurePredicate, runner: dict[str, Any]
) -> str:
    sizes = report["sizes"]
    original, minimal = sizes["original"], sizes["minimal"]
    final = report["final"]
    offline = bool(runner.get("cassette"))

    run_line = (
        "python3 reproduce.py --cassette cassette.json"
        if offline
        else f"python3 reproduce.py --base-url {runner.get('base_url') or '<your endpoint>'} "
        f"--model {runner.get('model') or '<model>'}"
    )

    lines = [
        "# Minimal reproducer",
        "",
        f"Produced by [mincontext](https://github.com/jimmyjames177414/mincontext) "
        f"{report['tool']['version']} from `{report['trace']['source']}`.",
        "",
        "## The bug",
        "",
        f"`{predicate.description or predicate.id}`",
        "",
        "The failure is defined by `predicate.json`: a "
        f"`{predicate.type}` predicate over the model's response. It is reproduced when at "
        f"least {runner.get('threshold')} of {runner.get('trials')} trials match.",
        "",
        "## Run it",
        "",
        "No installation. The script imports nothing outside the Python standard library.",
        "",
        "```bash",
        run_line,
        "```",
        "",
        "Exit status 0 means the failure reproduced.",
        "",
        "## What was measured",
        "",
        "| | units | token estimate | messages | documents | tool schemas | tool results |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| original | {original['units']} | {original['token_estimate']} | "
        f"{original['messages']} | {original['documents']} | {original['tool_schemas']} | "
        f"{original['tool_results']} |",
        f"| minimal | {minimal['units']} | {minimal['token_estimate']} | "
        f"{minimal['messages']} | {minimal['documents']} | {minimal['tool_schemas']} | "
        f"{minimal['tool_results']} |",
        "",
        f"- full context: {report['baseline']['text']}",
        f"- minimal context, fresh samples: {final['text']}",
        f"- token estimate reduced by {sizes['token_reduction_pct']}% "
        "(4-characters-per-token heuristic, not a tokenizer)",
        "",
    ]

    if report["warnings"]:
        lines.append("## Read this before trusting the reduction")
        lines.append("")
        for warning in report["warnings"]:
            lines.append(f"- {warning}")
        lines.append("")

    lines += [
        "## What is in here",
        "",
        "| file | what it is |",
        "|---|---|",
        "| `request.json` | the exact minimal request; the machine truth |",
        "| `runner.json` | provider, model, parameters and trial settings |",
        "| `predicate.json` | the exact definition of the failure |",
        "| `expected.json` | failing responses actually observed |",
        "| `manifest.json` | CXS v0.1 run manifest |",
        "| `trials.jsonl` | the verification trials behind the rate above |",
        "| `system.md`, `prompt.md`, `context/`, `tools.json` | the same request, readable |",
        "",
        "## Caveats",
        "",
        "- A rate is not a guarantee. The interval above is a Wilson score interval over the "
        "trials that were actually run; a different endpoint, quantisation or model version "
        "may not reproduce this at all.",
        _minimality_caveat(report),
    ]
    if offline:
        lines += [
            "- The packaged cassette is a recording or a labelled synthetic stand-in, not a "
            "live model. Check `cassette.json`'s `kind` and `label` fields before quoting "
            "any number from an offline run.",
        ]
    lines.append("")
    return "\n".join(lines)


def load_package(directory: str | Path) -> dict[str, Any]:
    """Read a reproducer package back. Raises if a required file is missing."""
    root = Path(directory)
    out: dict[str, Any] = {"root": root}
    for name in ("request.json", "predicate.json", "runner.json"):
        path = root / name
        if not path.exists():
            raise MinContextError(f"{root} is not a reproducer package: {name} is missing")
        out[name.removesuffix(".json")] = json.loads(path.read_text(encoding="utf-8"))
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        out["manifest"] = json.loads(manifest_path.read_text(encoding="utf-8"))
    return out


def describe_verification(failures: int, trials: int, threshold: int) -> str:
    verdict = "REPRODUCED" if failures >= threshold else "did not reproduce"
    return f"{format_rate(failures, trials)} -> {verdict} (needed {threshold}/{trials})"

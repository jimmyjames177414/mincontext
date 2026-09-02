"""Writing a CXS v0.1 results directory.

Layout, straight from the spec::

    results/<experiment_id>/
      manifest.json          # RunManifest
      interventions.json     # [Intervention]
      trials.jsonl           # one Trial per line, append-only, raw
      outcomes.jsonl         # one Outcome per line
      report.json            # aggregated + statistics
      report.md              # human-readable

``trials.jsonl`` is opened in append mode and flushed per line, never rewritten. A run that
crashes or is interrupted still leaves every model call it paid for on disk, which is the
single most useful reproducibility property in the format.
"""

from __future__ import annotations

import json
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

from . import __version__
from .cxs import CXS_VERSION, Intervention, ModelDescriptor, Outcome, Trial, utc_now
from .oracle import INCONCLUSIVE_WARN_FRACTION, Oracle, OracleResult
from .predicate import FailurePredicate
from .reduce import ReductionResult
from .trace import Trace
from .units import ContextTree, ContextUnit, estimate_tokens


class ResultsWriter:
    """Append-only sink for trials and outcomes. Also the oracle's ``sink``."""

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._trials: IO[str] = (self.directory / "trials.jsonl").open("a", encoding="utf-8")
        self._outcomes: IO[str] = (self.directory / "outcomes.jsonl").open("a", encoding="utf-8")
        self.trial_count = 0
        self.trials_by_intervention: dict[str, list[dict[str, Any]]] = {}

    def record(self, trial: Trial, outcome: Outcome) -> None:
        payload = trial.to_json()
        self._trials.write(json.dumps(payload) + "\n")
        self._trials.flush()
        self._outcomes.write(json.dumps(outcome.to_json()) + "\n")
        self._outcomes.flush()
        self.trial_count += 1
        self.trials_by_intervention.setdefault(trial.intervention_id, []).append(payload)

    def close(self) -> None:
        self._trials.close()
        self._outcomes.close()

    def __enter__(self) -> ResultsWriter:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def observe_determinism(responses: list[str], params: dict[str, Any]) -> str:
    """Report ``deterministic`` only if identical outputs were actually observed.

    CXS is explicit that a tool must not claim determinism it has not seen. Temperature 0 on
    its own is not evidence: plenty of endpoints are nondeterministic at temperature 0.
    """
    if len(responses) < 2:
        return "stochastic"
    if len(set(responses)) != 1:
        return "stochastic"
    temperature = params.get("temperature")
    if temperature is None or float(temperature) != 0.0:
        return "stochastic"
    return "deterministic"


def maximal_removed(tree: ContextTree, removed: frozenset[str]) -> list[str]:
    """Drop ids whose parent was also removed, so a selector reads as one line per deletion."""
    out = []
    for unit_id in sorted(removed):
        parent = tree[unit_id].parent if unit_id in tree else None
        if parent is None or parent not in removed:
            out.append(unit_id)
    return out


def build_interventions(tree: ContextTree, oracle: Oracle) -> list[Intervention]:
    """One Intervention per distinct subset the oracle actually evaluated, plus the control."""
    interventions: list[Intervention] = []
    for intervention_id, removed in oracle.interventions.items():
        if intervention_id == "noop":
            interventions.append(
                Intervention(
                    id="noop",
                    kind="noop",
                    description="Control arm: the full, unreduced context.",
                    deterministic=True,
                    implementation="mincontext.units.ContextTree.render:v1",
                )
            )
            continue
        ids = maximal_removed(tree, removed)
        interventions.append(
            Intervention(
                id=intervention_id,
                kind="remove",
                description=f"Remove {len(ids)} context unit(s).",
                deterministic=True,
                selector={"type": "unit_ids", "value": ids},
                implementation="mincontext.units.ContextTree.render:v1",
            )
        )
    interventions.sort(key=lambda i: (i.kind != "noop", i.id))
    return interventions


@dataclass
class Sizes:
    units: int
    token_estimate: int
    messages: int
    documents: int
    tool_schemas: int
    tool_results: int
    memory: int

    def to_json(self) -> dict[str, Any]:
        return {
            "units": self.units,
            "token_estimate": self.token_estimate,
            "messages": self.messages,
            "documents": self.documents,
            "tool_schemas": self.tool_schemas,
            "tool_results": self.tool_results,
            "memory": self.memory,
        }


def measure(tree: ContextTree, kept: frozenset[str]) -> Sizes:
    """Count what survives, at the top level, plus the token estimate of the rendered request."""
    surviving = [u for u in tree.units if u.id in kept]

    def count(kind: str) -> int:
        return sum(1 for u in surviving if u.kind == kind)

    return Sizes(
        units=len(surviving),
        token_estimate=tree.render(kept).token_estimate,
        messages=count("message"),
        documents=count("document"),
        tool_schemas=count("tool_schema"),
        tool_results=count("tool_result"),
        memory=count("memory"),
    )


def _oracle_result_json(result: OracleResult) -> dict[str, Any]:
    low, high = result.interval
    return {
        "verdict": result.verdict.value,
        "intervention_id": result.intervention_id,
        "failures": result.failures,
        "trials": result.trials,
        "rate": result.rate,
        "ci95": [low, high],
        "rounds_run": result.rounds_run,
        "round_failures": result.round_failures,
        "complete": result.complete,
        "text": result.describe(),
    }


def _unit_summary(unit: ContextUnit, tree: ContextTree, kept: frozenset[str]) -> dict[str, Any]:
    text = tree.text_of(unit, kept)
    preview = " ".join(text.split())
    return {
        "id": unit.id,
        "kind": unit.kind,
        "title": unit.title or unit.name,
        "token_estimate": estimate_tokens(text),
        "preview": preview[:160] + ("..." if len(preview) > 160 else ""),
    }


def build_report(
    *,
    trace: Trace,
    tree: ContextTree,
    oracle: Oracle,
    predicate: FailurePredicate,
    reduction: ReductionResult,
    model: ModelDescriptor,
    determinism: str,
    max_calls: int | None,
    unit_order: str,
    sample_failures: list[str],
) -> dict[str, Any]:
    """The aggregated, human-facing view of a run. Every rate carries an interval."""
    all_ids = frozenset(tree.all_ids())
    original = measure(tree, all_ids)
    minimal = measure(tree, reduction.kept)
    reduction_pct = (
        100.0 * (original.token_estimate - minimal.token_estimate) / original.token_estimate
        if original.token_estimate
        else 0.0
    )

    warnings: list[str] = []
    if reduction.partial:
        warnings.append(
            "PARTIAL: the call budget ran out before reduction finished. The result below is "
            "the smallest context found so far, not a 1-minimal one."
        )
    if not reduction.final.reproduced:
        warnings.append(
            "The reduced context did NOT clear the threshold on fresh samples "
            f"({reduction.final.describe()}). Treat the reduction as unverified: the "
            "accepted steps may have been lucky. Re-run with a higher --trials, or with "
            "--stats-mode mxn and more --mxn-rounds."
        )
    if oracle.too_flaky:
        warnings.append(
            f"{oracle.inconclusive} of {oracle.evaluations} subset evaluations were "
            f"inconclusive (>{int(INCONCLUSIVE_WARN_FRACTION * 100)}%). This failure is "
            "flaky enough that minimisation is unreliable; the reported minimal context is "
            "probably smaller than the honest answer."
        )

    return {
        "tool": {"name": "mincontext", "version": __version__},
        "experiment_id": oracle.experiment_id,
        "created_at": utc_now(),
        "trace": {
            "id": trace.id,
            "source": trace.source_name,
            "sha256": trace.source_sha256,
            "format": trace.source_format,
            "description": trace.description,
        },
        "model": model.to_json(),
        "determinism": determinism,
        "predicate": predicate.to_json(),
        "oracle": {
            "stats_mode": oracle.stats_mode,
            "trials_per_round": oracle.n,
            "threshold": oracle.k,
            "rounds": oracle.m,
            "settings": oracle.describe_settings(),
            "unit_order": unit_order,
        },
        "baseline": _oracle_result_json(reduction.baseline),
        "final": _oracle_result_json(reduction.final),
        "sizes": {
            "original": original.to_json(),
            "minimal": minimal.to_json(),
            "token_reduction_pct": round(reduction_pct, 1),
        },
        "steps": [
            {
                "level": step.level,
                "level_name": step.level_name,
                "stage": step.stage,
                "candidates": step.candidates,
                "survivors": step.survivors,
                "removed": step.removed,
                "evaluations": step.evaluations,
                "model_calls": step.model_calls,
                "budget_exhausted": step.budget_exhausted,
            }
            for step in reduction.steps
        ],
        "kept_units": [
            _unit_summary(u, tree, reduction.kept) for u in tree.units if u.id in reduction.kept
        ],
        "budget": {
            "model_calls": oracle.budget.used,
            "max_calls": max_calls,
            "cache_hits": oracle.cache.hits,
            "cache_misses": oracle.cache.misses,
            "evaluations": oracle.evaluations,
        },
        "flakiness": {
            "evaluations": oracle.evaluations,
            "inconclusive": oracle.inconclusive,
            "fraction": round(oracle.inconclusive_fraction, 4),
            "too_flaky": oracle.too_flaky,
        },
        "sample_failing_responses": sample_failures[:3],
        "partial": reduction.partial,
        "warnings": warnings,
    }


def build_manifest(
    *,
    report: dict[str, Any],
    trace: Trace,
    model: ModelDescriptor,
    interventions: list[Intervention],
    predicate: FailurePredicate,
    oracle: Oracle,
    determinism: str,
    notes: str = "",
) -> dict[str, Any]:
    """A CXS ``RunManifest``.

    ``interventions`` here is the *reported* pair: the mandatory ``noop`` control arm and the
    final reduced context. Every subset the reducer actually evaluated -- hundreds of them,
    one per ddmin candidate -- is in ``interventions.json`` beside it, which is what
    ``trials.jsonl`` references. ``docs/cxs-conformance.md`` states this reading of the spec
    explicitly rather than leaving a reader to infer it.
    """
    reported = [i for i in interventions if i.kind == "noop"]
    final_id = report["final"].get("intervention_id")
    reported.extend(i for i in interventions if i.id == final_id and i.kind != "noop")
    return {
        "cxs_version": CXS_VERSION,
        "experiment_id": oracle.experiment_id,
        "tool": {"name": "mincontext", "version": __version__},
        "created_at": report["created_at"],
        "models": [model.to_json()],
        "interventions": [i.to_json() for i in (reported or interventions[:1])],
        "dataset": {
            "name": trace.source_name,
            "sha256": trace.source_sha256,
            "n_items": 1,
            "source": trace.source_format,
        },
        "scorer": predicate.scorer_id,
        "repeats": oracle.n * oracle.m,
        "seed": model.params.get("seed"),
        "determinism": determinism,
        "cache": {"hits": oracle.cache.hits, "misses": oracle.cache.misses},
        "totals": {
            "model_calls": oracle.budget.used,
            "prompt_tokens": None,
            "completion_tokens": None,
        },
        "environment": {
            "python": platform.python_version(),
            "platform": sys.platform,
        },
        "notes": notes,
    }


def render_report_md(report: dict[str, Any]) -> str:
    """The human-readable twin of ``report.json``."""
    sizes = report["sizes"]
    original, minimal = sizes["original"], sizes["minimal"]
    lines: list[str] = []
    add = lines.append

    add(f"# MinContext run `{report['experiment_id']}`")
    add("")
    add(f"- trace: `{report['trace']['source']}` (`{report['trace']['id']}`)")
    add(f"- model: `{report['model']['model']}` via `{report['model']['provider']}`")
    add(f"- determinism observed: **{report['determinism']}**")
    add(f"- oracle: {report['oracle']['settings']}")
    add(f"- unit order: `{report['oracle']['unit_order']}`")
    add("")

    for warning in report["warnings"]:
        add(f"> **Warning.** {warning}")
        add("")

    add("## Result")
    add("")
    add("| | units | token estimate | messages | documents | tool schemas | tool results |")
    add("|---|---:|---:|---:|---:|---:|---:|")
    for label, side in (("original", original), ("minimal", minimal)):
        add(
            f"| {label} | {side['units']} | {side['token_estimate']} | {side['messages']} | "
            f"{side['documents']} | {side['tool_schemas']} | {side['tool_results']} |"
        )
    add("")
    add(
        f"Token estimate reduced by **{sizes['token_reduction_pct']}%** "
        "(4-characters-per-token heuristic, not a tokenizer)."
    )
    add("")
    add(f"- reproduction on the full context: {report['baseline']['text']}")
    add(f"- reproduction on the minimal context, fresh samples: {report['final']['text']}")
    add("")

    add("## What survived")
    add("")
    if report["kept_units"]:
        for unit in report["kept_units"]:
            title = f" - {unit['title']}" if unit["title"] else ""
            add(f"- `{unit['id']}` ({unit['kind']}{title}, ~{unit['token_estimate']} tokens)")
            if unit["preview"]:
                add(f"  > {unit['preview']}")
    else:
        add("_Nothing removable survived; only pinned units remain._")
    add("")

    add("## Reduction path")
    add("")
    add("| level | stage | candidates | survivors | evaluations | model calls |")
    add("|---|---|---:|---:|---:|---:|")
    for step in report["steps"]:
        add(
            f"| {step['level']} ({step['level_name']}) | {step['stage']} | "
            f"{step['candidates']} | {step['survivors']} | {step['evaluations']} | "
            f"{step['model_calls']} |"
        )
    add("")

    budget = report["budget"]
    flakiness = report["flakiness"]
    add("## Cost and reliability")
    add("")
    add(
        f"- model calls: {budget['model_calls']}"
        + (f" of a {budget['max_calls']} cap" if budget["max_calls"] else " (no cap set)")
    )
    add(f"- cache: {budget['cache_hits']} hits, {budget['cache_misses']} misses")
    add(
        f"- subset evaluations: {flakiness['evaluations']}, of which "
        f"{flakiness['inconclusive']} inconclusive ({flakiness['fraction'] * 100:.1f}%)"
    )
    add("")

    add("## Predicate")
    add("")
    add("```json")
    add(json.dumps(report["predicate"], indent=2))
    add("```")
    add("")
    return "\n".join(lines) + "\n"

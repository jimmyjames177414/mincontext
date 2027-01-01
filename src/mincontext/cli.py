"""Command line interface. ``argparse`` from the standard library, no click, no typer.

    mincontext reduce trace.json --predicate 'contains:delete_user' \\
        --model qwen3:8b --base-url http://localhost:11434/v1 \\
        --trials 10 --threshold 8 --out ./reproducer --max-calls 2000

    mincontext reduce trace.json --predicate-file bug.json --dry-run
    mincontext verify ./reproducer
    mincontext show trace.json
    mincontext --version

Exit codes: 0 reduced and verified, 1 error, 2 the failure did not reproduce on the full
context (the baseline gate), 3 the reduced context did not verify on fresh samples.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, TextIO

from . import __version__
from .cache import ResponseCache
from .cxs import ModelDescriptor, new_ulid
from .errors import BaselineNotReproducedError, BudgetExhausted, MinContextError
from .oracle import CallBudget, Oracle
from .package import PACKAGE_VERSION, describe_verification, load_package, write_package
from .predicate import FailurePredicate, PredicateSource, load_predicate_file, parse_predicate_arg
from .providers import Provider
from .providers.cassette import CassetteProvider
from .providers.mock import MockProvider
from .providers.openai_compat import OpenAICompatProvider
from .reduce import reduce_context
from .report import (
    ResultsWriter,
    build_interventions,
    build_manifest,
    build_report,
    observe_determinism,
    render_report_md,
)
from .stats import format_rate
from .trace import Trace, load_trace
from .units import ContextUnit, RenderedRequest

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_BASELINE = 2
EXIT_UNVERIFIED = 3


class Console:
    def __init__(self, stream: TextIO, quiet: bool = False) -> None:
        self.stream = stream
        self.quiet = quiet

    def say(self, message: str = "") -> None:
        if not self.quiet:
            self.stream.write(message + "\n")


# --------------------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mincontext",
        description=(
            "Shrink a failing LLM or agent context to a minimal reproducer someone else can run."
        ),
    )
    parser.add_argument("--version", action="version", version=f"mincontext {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    reduce_parser = subparsers.add_parser(
        "reduce", help="minimise a failing context and emit a reproducer package"
    )
    reduce_parser.add_argument("trace", help="trace JSON: native format or OpenAI messages")
    _add_predicate_args(reduce_parser)
    _add_provider_args(reduce_parser)
    _add_oracle_args(reduce_parser)
    reduce_parser.add_argument("--out", default="./reproducer", help="reproducer package directory")
    reduce_parser.add_argument("--results-dir", default="./results", help="CXS results root")
    reduce_parser.add_argument(
        "--unit-order",
        choices=("staged", "flat"),
        default="staged",
        help="staged reduces one unit kind at a time (cheaper); flat does one pass over all",
    )
    reduce_parser.add_argument(
        "--levels",
        type=int,
        default=2,
        choices=(0, 1, 2),
        help="deepest level to descend to: 0 units, 1 paragraphs, 2 sentences",
    )
    reduce_parser.add_argument(
        "--dry-run", action="store_true", help="cost the run and exit without calling a model"
    )
    reduce_parser.add_argument("--json", action="store_true", help="machine-readable stdout")
    reduce_parser.add_argument("--quiet", action="store_true")

    verify_parser = subparsers.add_parser(
        "verify", help="re-run a reproducer package and report its reproduction rate"
    )
    verify_parser.add_argument("package", help="a directory written by 'mincontext reduce --out'")
    _add_provider_args(verify_parser)
    verify_parser.add_argument("--trials", type=int, default=None)
    verify_parser.add_argument("--threshold", type=int, default=None)
    verify_parser.add_argument("--allow-script", action="store_true")
    verify_parser.add_argument("--json", action="store_true")
    verify_parser.add_argument("--quiet", action="store_true")

    show_parser = subparsers.add_parser(
        "show", help="print the context unit tree with ids and token estimates"
    )
    show_parser.add_argument("trace")
    show_parser.add_argument(
        "--levels", type=int, default=0, choices=(0, 1, 2), help="how deep to print"
    )
    show_parser.add_argument("--json", action="store_true")
    show_parser.add_argument("--quiet", action="store_true")
    return parser


def _add_predicate_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("failure predicate")
    group.add_argument(
        "--predicate",
        help="TYPE:VALUE, e.g. 'contains:delete_user', 'regex:(?i)delete_user', "
        "'json_path:tool_calls[0].function.name==delete_user'",
    )
    group.add_argument("--predicate-file", help="JSON file holding a CXS FailurePredicate")
    group.add_argument(
        "--allow-script",
        action="store_true",
        help="permit a script/exit_code predicate that came from a file to run a command",
    )


def _add_provider_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("model provider")
    group.add_argument(
        "--provider",
        choices=("openai-compat", "cassette", "mock"),
        default=None,
        help="defaults to cassette when --cassette is given, otherwise openai-compat",
    )
    group.add_argument("--base-url", default=None, help="e.g. http://localhost:11434/v1")
    group.add_argument("--model", default=None)
    group.add_argument("--api-key-env", default="OPENAI_API_KEY")
    group.add_argument("--cassette", default=None, help="recorded or synthetic responses, offline")
    group.add_argument("--temperature", type=float, default=None)
    group.add_argument("--top-p", type=float, default=None)
    group.add_argument("--max-tokens", type=int, default=None)
    group.add_argument("--model-seed", type=int, default=None, help="passed through to the model")
    group.add_argument("--seed", type=int, default=0, help="seed for offline cassette draws")


def _add_oracle_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("oracle and budget")
    group.add_argument("--trials", type=int, default=10, help="N, trials per round")
    group.add_argument(
        "--threshold", type=int, default=8, help="K, failures out of N needed in each round"
    )
    group.add_argument("--mxn-rounds", type=int, default=3, help="M, replications (mxn mode)")
    group.add_argument(
        "--stats-mode",
        choices=("mxn", "kofn"),
        default="mxn",
        help="mxn is Groce & Holmes dynamic sampling (default); kofn is a single K-of-N round",
    )
    group.add_argument(
        "--determinism",
        choices=("auto", "stochastic", "deterministic"),
        default="auto",
        help="'deterministic' drops repeat_index from the cache key; only use it if you know",
    )
    group.add_argument("--max-calls", type=int, default=None, help="hard stop on model calls")
    group.add_argument("--cache-dir", default=None)
    group.add_argument("--no-cache", action="store_true")


# --------------------------------------------------------------------------- helpers


def resolve_predicate(args: argparse.Namespace, trace: Trace) -> FailurePredicate:
    if args.predicate and args.predicate_file:
        raise MinContextError("use --predicate or --predicate-file, not both")
    if args.predicate:
        return parse_predicate_arg(args.predicate)
    if args.predicate_file:
        return load_predicate_file(args.predicate_file)
    if trace.predicate:
        return FailurePredicate.from_json(trace.predicate, source=PredicateSource.FILE)
    raise MinContextError(
        "no failure predicate. Pass --predicate 'contains:...', --predicate-file bug.json, "
        "or put a 'predicate' block in the trace."
    )


def build_provider(
    args: argparse.Namespace, trace_model: ModelDescriptor
) -> tuple[Provider, str | None]:
    """Return the provider and, if one was used, the cassette path to package alongside."""
    choice = args.provider or ("cassette" if args.cassette else "openai-compat")
    params: dict[str, Any] = dict(trace_model.params)
    for name, value in (
        ("temperature", args.temperature),
        ("top_p", args.top_p),
        ("max_tokens", args.max_tokens),
        ("seed", args.model_seed),
    ):
        if value is not None:
            params[name] = value

    if choice == "cassette":
        if not args.cassette:
            raise MinContextError("--provider cassette needs --cassette PATH")
        return CassetteProvider.from_file(args.cassette, seed=args.seed), args.cassette
    if choice == "mock":
        return MockProvider(model=args.model or trace_model.model or "mock", params=params), None

    base_url = args.base_url or trace_model.base_url
    model = args.model or trace_model.model
    if not base_url:
        raise MinContextError(
            "--base-url is required for the openai-compat provider "
            "(e.g. http://localhost:11434/v1 for Ollama)"
        )
    if not model:
        raise MinContextError("--model is required for the openai-compat provider")
    return (
        OpenAICompatProvider(
            base_url=base_url, model=model, api_key_env=args.api_key_env, params=params
        ),
        None,
    )


def _ddmin_worst_case(n: int) -> int:
    """Quadratic worst case commonly quoted for ddmin: n^2 + 3n subset tests."""
    return n * n + 3 * n if n > 1 else 1


# --------------------------------------------------------------------------- commands


def command_show(args: argparse.Namespace, out: TextIO) -> int:
    trace = load_trace(args.trace)
    tree = trace.tree
    tree.expand_to(args.levels)
    if args.json:
        payload = {
            "trace": {"id": trace.id, "source": trace.source_name, "format": trace.source_format},
            "question": tree.question,
            "units": [u.to_cxs() for u in tree.all_units() if u.depth <= args.levels],
        }
        out.write(json.dumps(payload, indent=2) + "\n")
        return EXIT_OK

    console = Console(out, args.quiet)
    total = tree.render(frozenset(tree.all_ids())).token_estimate
    console.say(f"{trace.source_name}  ({trace.source_format})")
    console.say(f"trace id       {trace.id}")
    console.say(f"prompt size    ~{total} tokens (4-chars-per-token estimate)")
    console.say(f"removable      {len(tree.removable_ids(0))} of {len(tree.units)} top-level units")
    console.say()
    for unit in tree.units:
        _print_unit(console, unit, args.levels)
    if tree.question is not None:
        console.say(f"  [pinned] question ({len(tree.question) // 4 + 1} tokens est.)")
        console.say(f"           {' '.join(tree.question.split())[:100]}")
    return EXIT_OK


def _print_unit(console: Console, unit: ContextUnit, levels: int) -> None:
    indent = "  " * (unit.depth + 1)
    lock = " " if unit.removable else "*"
    label = unit.title or unit.name or ""
    preview = " ".join(unit.text.split())[:70]
    console.say(
        f"{indent}{lock}{unit.id:<28} {unit.kind:<12} ~{unit.token_estimate:>5}t  "
        f"{label[:24]:<24} {preview}"
    )
    if unit.depth < levels:
        for child in unit.children:
            _print_unit(console, child, levels)


def command_reduce(args: argparse.Namespace, out: TextIO) -> int:
    console = Console(out, args.quiet or args.json)
    trace = load_trace(args.trace)
    tree = trace.tree
    predicate = resolve_predicate(args, trace)
    predicate.require_permission(args.allow_script)

    if args.threshold > args.trials:
        raise MinContextError("--threshold cannot exceed --trials")
    # The predicate is written into the package, so it has to carry the settings of this run.
    rate = args.threshold / max(args.trials, 1)
    predicate = replace(predicate, trials=args.trials, threshold=rate)

    rounds = args.mxn_rounds if args.stats_mode == "mxn" else 1
    per_verdict = args.trials * rounds
    removable = len(tree.removable_ids(0))

    if args.dry_run:
        return _dry_run(args, console, out, trace, per_verdict, removable, rounds)

    provider, cassette_path = build_provider(args, trace.model)
    descriptor = provider.describe()

    experiment_id = new_ulid()
    results_dir = Path(args.results_dir) / experiment_id
    stochastic = args.determinism != "deterministic"

    cache = ResponseCache(
        Path(args.cache_dir) if args.cache_dir else None, enabled=not args.no_cache
    )
    with cache, ResultsWriter(results_dir) as writer:
        oracle = Oracle(
            tree,
            provider,
            predicate,
            cache=cache,
            budget=CallBudget(args.max_calls),
            trials=args.trials,
            threshold=args.threshold,
            rounds=rounds,
            stats_mode=args.stats_mode,
            stochastic=stochastic,
            experiment_id=experiment_id,
            sink=writer.record,
        )
        console.say(f"oracle: {oracle.describe_settings()}")
        try:
            reduction = reduce_context(
                tree,
                oracle,
                unit_order=args.unit_order,
                max_level=args.levels,
                progress=console.say,
            )
        except BaselineNotReproducedError as exc:
            out.write(f"\nBASELINE GATE: {exc}\n")
            return EXIT_BASELINE
        except BudgetExhausted as exc:
            out.write(f"\n{exc}\n")
            return EXIT_ERROR

        determinism = (
            args.determinism
            if args.determinism in {"stochastic", "deterministic"}
            else observe_determinism(reduction.baseline.responses, descriptor.params)
        )
        sample_failures = reduction.final.failing_responses() or (
            reduction.baseline.failing_responses()
        )

        report = build_report(
            trace=trace,
            tree=tree,
            oracle=oracle,
            predicate=predicate,
            reduction=reduction,
            model=descriptor,
            determinism=determinism,
            max_calls=args.max_calls,
            unit_order=args.unit_order,
            sample_failures=sample_failures,
        )
        interventions = build_interventions(tree, oracle)
        manifest = build_manifest(
            report=report,
            trace=trace,
            model=descriptor,
            interventions=interventions,
            predicate=predicate,
            oracle=oracle,
            determinism=determinism,
        )

        (results_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        (results_dir / "interventions.json").write_text(
            json.dumps([i.to_json() for i in interventions], indent=2) + "\n", encoding="utf-8"
        )
        (results_dir / "report.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        (results_dir / "report.md").write_text(render_report_md(report), encoding="utf-8")

        runner = {
            "package_version": PACKAGE_VERSION,
            "provider": descriptor.provider,
            "base_url": descriptor.base_url,
            "model": descriptor.model,
            "params": descriptor.params,
            "api_key_env": args.api_key_env,
            "trials": args.trials,
            "threshold": args.threshold,
            "rounds": rounds,
            "stats_mode": args.stats_mode,
            "seed": args.seed,
            "cassette": None,
        }
        package_dir = write_package(
            args.out,
            tree=tree,
            kept=reduction.kept,
            request=tree.render(reduction.kept),
            predicate=predicate,
            model=descriptor,
            manifest=manifest,
            report=report,
            trials=writer.trials_by_intervention.get(reduction.final.intervention_id, []),
            sample_failures=sample_failures,
            runner=runner,
            cassette_source=cassette_path,
        )

    if args.json:
        out.write(
            json.dumps(
                {**report, "package": str(package_dir), "results": str(results_dir)}, indent=2
            )
            + "\n"
        )
    elif not args.quiet:
        _print_summary(out, report, package_dir, results_dir)
    return EXIT_OK if reduction.final.reproduced else EXIT_UNVERIFIED


def _dry_run(
    args: argparse.Namespace,
    console: Console,
    out: TextIO,
    trace: Trace,
    per_verdict: int,
    removable: int,
    rounds: int,
) -> int:
    tree = trace.tree
    full = tree.render(frozenset(tree.all_ids()))
    baseline_calls = per_verdict
    worst = _ddmin_worst_case(removable) * per_verdict
    payload = {
        "dry_run": True,
        "trace": trace.source_name,
        "removable_units_level0": removable,
        "prompt_token_estimate": full.token_estimate,
        "model_calls_per_verdict": per_verdict,
        "baseline_gate_model_calls": baseline_calls,
        "reduction_worst_case_model_calls_level0": worst,
        "max_calls": args.max_calls,
    }
    if args.json:
        out.write(json.dumps(payload, indent=2) + "\n")
        return EXIT_OK
    console.say("dry run: no model will be called")
    console.say()
    console.say(f"trace                 {trace.source_name}")
    console.say(f"removable units       {removable} at level 0")
    console.say(f"full prompt           ~{full.token_estimate} tokens (4-chars-per-token estimate)")
    console.say(
        f"oracle                {args.stats_mode}: {rounds} round(s) of {args.trials} trials, "
        f"threshold {args.threshold}"
    )
    console.say(f"calls per verdict     up to {per_verdict} (early exit often makes it fewer)")
    console.say()
    console.say(f"baseline gate         exactly {baseline_calls} model calls")
    console.say(f"level 0 worst case    {worst} model calls")
    console.say(
        "                      Upper bound, not a prediction: ddmin's quadratic worst case\n"
        "                      (n^2 + 3n subset tests) times the calls per verdict, before\n"
        "                      any cache hits or early exits. Real runs are usually far\n"
        "                      below it. Whole units only: paragraphs, sentences and the last\n"
        "                      check on fresh samples come on top. Set --max-calls to cap\n"
        "                      spending."
    )
    if args.max_calls:
        console.say(f"your cap              {args.max_calls} model calls")
    return EXIT_OK


def _print_summary(out: TextIO, report: dict[str, Any], package: Path, results: Path) -> None:
    console = Console(out)
    sizes = report["sizes"]
    original, minimal = sizes["original"], sizes["minimal"]
    console.say()
    console.say("  " + "-" * 62)
    console.say(
        f"  original   {original['units']:>4} units   ~{original['token_estimate']:>6} tokens   "
        f"{original['documents']} docs, {original['tool_schemas']} tools"
    )
    console.say(
        f"  minimal    {minimal['units']:>4} units   ~{minimal['token_estimate']:>6} tokens   "
        f"{minimal['documents']} docs, {minimal['tool_schemas']} tools"
    )
    console.say(f"  reduction  {sizes['token_reduction_pct']}% of the token estimate")
    console.say("  " + "-" * 62)
    console.say(f"  full context     {report['baseline']['text']}")
    console.say(f"  minimal context  {report['final']['text']}  (fresh samples)")
    console.say(
        f"  model calls      {report['budget']['model_calls']}"
        f"  ({report['budget']['cache_hits']} cache hits)"
    )
    console.say()
    for warning in report["warnings"]:
        console.say(f"  WARNING: {warning}")
    if report["warnings"]:
        console.say()
    console.say(f"  reproducer  {package}")
    console.say(f"  results     {results}")
    console.say(f"  run it      python3 {package}/reproduce.py --help")


def command_verify(args: argparse.Namespace, out: TextIO) -> int:
    console = Console(out, args.quiet or args.json)
    package = load_package(args.package)
    runner = package["runner"]
    predicate = FailurePredicate.from_json(package["predicate"], source=PredicateSource.FILE)
    predicate.require_permission(args.allow_script)

    trials = args.trials if args.trials is not None else int(runner.get("trials", 10))
    threshold = args.threshold if args.threshold is not None else int(runner.get("threshold", 8))

    cassette_name = args.cassette or runner.get("cassette")
    if cassette_name:
        path = Path(cassette_name)
        if not path.is_absolute():
            path = Path(package["root"]) / path
        provider: Provider = CassetteProvider.from_file(path, seed=args.seed)
    else:
        base_url = args.base_url or runner.get("base_url")
        model = args.model or runner.get("model")
        if not base_url or not model:
            raise MinContextError(
                "this package has no cassette, so verifying it needs --base-url and --model"
            )
        provider = OpenAICompatProvider(
            base_url=base_url,
            model=model,
            api_key_env=args.api_key_env,
            params=dict(runner.get("params") or {}),
        )

    request_json = package["request"]
    request = RenderedRequest(
        messages=list(request_json.get("messages", [])), tools=request_json.get("tools")
    )

    failures = 0
    for repeat_index in range(trials):
        response = provider.complete(request, repeat_index=repeat_index)
        if predicate.evaluate(response.text)[0]:
            failures += 1

    reproduced = failures >= threshold
    if args.json:
        out.write(
            json.dumps(
                {
                    "package": str(package["root"]),
                    "reproduced": reproduced,
                    "failures": failures,
                    "trials": trials,
                    "threshold": threshold,
                    "rate_text": format_rate(failures, trials),
                },
                indent=2,
            )
            + "\n"
        )
    else:
        console.say(f"package    {package['root']}")
        console.say(f"predicate  {predicate.id} ({predicate.type})")
        console.say(f"result     {describe_verification(failures, trials, threshold)}")
    return EXIT_OK if reproduced else EXIT_UNVERIFIED


# --------------------------------------------------------------------------- entry point


def main(argv: list[str] | None = None, out: TextIO | None = None) -> int:
    stream = out if out is not None else sys.stdout
    parser = build_parser()
    args = parser.parse_args(argv)
    handlers = {"reduce": command_reduce, "verify": command_verify, "show": command_show}
    try:
        return handlers[args.command](args, stream)
    except MinContextError as exc:
        sys.stderr.write(f"mincontext: {exc}\n")
        return EXIT_ERROR
    except KeyboardInterrupt:
        sys.stderr.write("mincontext: interrupted\n")
        return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())

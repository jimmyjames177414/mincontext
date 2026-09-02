#!/usr/bin/env python3
"""Standalone reproducer for a minimised AI failure. Python standard library only.

Copied verbatim into every reproducer package MinContext emits. It deliberately imports
nothing outside the standard library and nothing from ``mincontext``, so whoever you hand the
package to can run it without installing anything:

    python3 reproduce.py --base-url http://localhost:11434/v1 --model qwen3:8b
    python3 reproduce.py --cassette cassette.json        # offline, if one was packaged

It re-sends the minimal request N times, applies the packaged failure predicate to each
answer, and prints the reproduction rate with a Wilson score interval. Exit status 0 means
the failure reproduced at the packaged threshold.

Safety: this script will not run ``script`` or ``exit_code`` predicates. Those execute a
command, and a reproducer you were handed by a stranger is exactly the wrong place to do
that. If a package carries one, the command is printed for you to read and run yourself.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
import sys
import urllib.error
import urllib.request
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
Z_95 = 1.959963984540054
EXECUTING_TYPES = ("script", "exit_code")


# --------------------------------------------------------------------------- statistics


def wilson_interval(successes: int, trials: int) -> tuple[float, float]:
    if trials == 0:
        return (0.0, 1.0)
    n = float(trials)
    p_hat = successes / n
    z2 = Z_95 * Z_95
    denominator = 1.0 + z2 / n
    centre = (p_hat + z2 / (2.0 * n)) / denominator
    margin = (Z_95 / denominator) * math.sqrt(p_hat * (1.0 - p_hat) / n + z2 / (4.0 * n * n))
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def format_rate(successes: int, trials: int) -> str:
    if trials == 0:
        return "0/0 (no trials)"
    low, high = wilson_interval(successes, trials)
    pct = round(100.0 * successes / trials)
    return f"{successes}/{trials} ({pct}%, 95% CI [{round(low * 100)}%, {round(high * 100)}%])"


# --------------------------------------------------------------------------- predicate


def resolve_path(data: Any, path: str) -> tuple[bool, Any]:
    current = data
    for name, index in re.findall(r"([^.\[\]]+)|\[(-?\d+)\]", path):
        if name:
            if not isinstance(current, dict) or name not in current:
                return False, None
            current = current[name]
        else:
            if not isinstance(current, list):
                return False, None
            position = int(index)
            if not -len(current) <= position < len(current):
                return False, None
            current = current[position]
    return True, current


def parse_json_ish(text: str) -> Any:
    stripped = text.strip()
    if stripped:
        try:
            return json.loads(stripped)
        except ValueError:
            pass
    fence = re.search(r"```(?:json)?\s*(.+?)```", text, re.DOTALL)
    if fence:
        try:
            return json.loads(fence.group(1).strip())
        except ValueError:
            return None
    return None


def predicate_matches(predicate: dict[str, Any], text: str) -> bool:
    kind = predicate["type"]
    spec = predicate.get("spec") or {}
    if kind in ("contains", "not_contains"):
        needle = str(spec["value"])
        found = (
            needle in text if spec.get("case_sensitive", False) else needle.lower() in text.lower()
        )
        matched = found if kind == "contains" else not found
    elif kind == "regex":
        flags = re.IGNORECASE if spec.get("ignore_case", False) else 0
        if spec.get("dot_all", False):
            flags |= re.DOTALL
        matched = re.search(str(spec["pattern"]), text, flags) is not None
    elif kind == "exact":
        got = text.strip() if spec.get("strip", True) else text
        matched = got == str(spec["value"])
    elif kind == "json_path":
        data = parse_json_ish(text)
        found, value = (False, None) if data is None else resolve_path(data, str(spec["path"]))
        if not found:
            matched = False
        elif "equals" in spec:
            matched = value == spec["equals"]
        elif "contains" in spec:
            matched = str(spec["contains"]) in str(value)
        else:
            matched = bool(spec.get("exists", True))
    else:
        raise SystemExit(f"reproduce.py cannot evaluate a {kind!r} predicate")
    return matched == bool(predicate.get("expect", True))


# --------------------------------------------------------------------------- providers


def canonical_json(request: dict[str, Any]) -> str:
    return json.dumps(request, sort_keys=True, separators=(",", ":"))


def prompt_sha256(request: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json(request).encode("utf-8")).hexdigest()


def flatten_prompt(request: dict[str, Any]) -> str:
    parts = [str(m.get("content", "")) for m in request.get("messages", [])]
    for tool in request.get("tools") or []:
        function = tool.get("function", {})
        parts.append(str(function.get("name", "")))
        parts.append(str(function.get("description", "")))
    return "\n".join(parts)


def parse_choices(raw: Any) -> list[tuple[str, float]]:
    if isinstance(raw, str):
        return [(raw, 1.0)]
    choices: list[tuple[str, float]] = []
    for entry in raw:
        if isinstance(entry, str):
            choices.append((entry, 1.0))
        else:
            choices.append((str(entry["text"]), float(entry.get("weight", 1.0))))
    return choices


def cassette_answer(
    cassette: dict[str, Any], request: dict[str, Any], repeat_index: int, seed: int
) -> str:
    digest = prompt_sha256(request)
    entry = (cassette.get("exact") or {}).get(digest)
    choices: list[tuple[str, float]] | None = None
    if entry is not None:
        choices = parse_choices(entry.get("responses", entry) if isinstance(entry, dict) else entry)
    else:
        prompt = flatten_prompt(request)
        for rule in cassette.get("rules") or []:
            when = rule.get("when") or {}
            if any(needle not in prompt for needle in when.get("contains", ())):
                continue
            if any(needle in prompt for needle in when.get("not_contains", ())):
                continue
            if not all(re.search(p, prompt) for p in when.get("regex", ())):
                continue
            choices = parse_choices(rule["responses"])
            break
        if choices is None:
            default = cassette.get("default")
            if default is None:
                raise SystemExit(
                    f"cassette has no response for prompt {digest[:12]} and no default"
                )
            choices = parse_choices(
                default.get("responses", default) if isinstance(default, dict) else default
            )
    if len(choices) == 1:
        return choices[0][0]
    material = "{}|{}|{}".format(seed, digest, repeat_index).encode("utf-8")
    word = struct.unpack(">Q", hashlib.sha256(material).digest()[:8])[0]
    position = (word / float(1 << 64)) * sum(weight for _, weight in choices)
    running = 0.0
    for text, weight in choices:
        running += weight
        if position < running:
            return text
    return choices[-1][0]


def http_answer(
    request: dict[str, Any], runner: dict[str, Any], base_url: str, model: str, api_key: str
) -> str:
    payload: dict[str, Any] = {"model": model, "messages": request["messages"]}
    if request.get("tools"):
        payload["tools"] = request["tools"]
    for key in ("temperature", "top_p", "max_tokens", "seed"):
        value = (runner.get("params") or {}).get(key)
        if value is not None:
            payload[key] = value
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    url = base_url.rstrip("/") + "/chat/completions"
    http_request = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
    )
    try:
        with urllib.request.urlopen(http_request, timeout=120) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise SystemExit(
            f"{url} returned HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[:300]}"
        )
    except urllib.error.URLError as exc:
        raise SystemExit(f"{url} is unreachable: {exc}")
    message = (data.get("choices") or [{}])[0].get("message") or {}
    content = message.get("content")
    if isinstance(content, str) and content.strip():
        return content
    if message.get("tool_calls"):
        return json.dumps({"tool_calls": message["tool_calls"]}, sort_keys=True)
    return content if isinstance(content, str) else ""


# --------------------------------------------------------------------------- entry point


def load(name: str) -> Any:
    with open(os.path.join(HERE, name), encoding="utf-8") as handle:
        return json.load(handle)


def main(argv: list[str] | None = None) -> int:
    runner = load("runner.json")
    parser = argparse.ArgumentParser(
        description="Re-run a minimised AI failure and report whether it still reproduces."
    )
    parser.add_argument("--base-url", default=runner.get("base_url") or "")
    parser.add_argument("--model", default=runner.get("model") or "")
    parser.add_argument("--api-key-env", default=runner.get("api_key_env") or "OPENAI_API_KEY")
    parser.add_argument("--cassette", default=runner.get("cassette") or "")
    parser.add_argument("--trials", type=int, default=int(runner.get("trials", 10)))
    parser.add_argument(
        "--threshold",
        type=int,
        default=int(runner.get("threshold", 8)),
        help="how many of --trials must fail for this to count as reproduced",
    )
    parser.add_argument("--seed", type=int, default=int(runner.get("seed", 0)))
    parser.add_argument("--json", action="store_true", help="print machine-readable output")
    args = parser.parse_args(argv)

    request = load("request.json")
    predicate = load("predicate.json")

    if predicate["type"] in EXECUTING_TYPES:
        sys.stderr.write(
            "This package's predicate runs a command, which reproduce.py will not do for you.\n"
            "Read it and decide for yourself:\n\n    "
            + repr((predicate.get("spec") or {}).get("command"))
            + "\n"
        )
        return 4

    cassette = None
    if args.cassette:
        path = args.cassette
        if not os.path.isabs(path):
            path = os.path.join(HERE, path)
        with open(path, encoding="utf-8") as handle:
            cassette = json.load(handle)
    elif not args.base_url:
        sys.stderr.write("Need --base-url (an OpenAI-compatible endpoint) or --cassette.\n")
        return 2

    api_key = os.environ.get(args.api_key_env, "")
    failures = 0
    responses: list[str] = []
    for repeat_index in range(args.trials):
        if cassette is not None:
            text = cassette_answer(cassette, request, repeat_index, args.seed)
        else:
            text = http_answer(request, runner, args.base_url, args.model, api_key)
        responses.append(text)
        if predicate_matches(predicate, text):
            failures += 1

    reproduced = failures >= args.threshold
    low, high = wilson_interval(failures, args.trials)
    if args.json:
        print(
            json.dumps(
                {
                    "reproduced": reproduced,
                    "failures": failures,
                    "trials": args.trials,
                    "threshold": args.threshold,
                    "rate": failures / args.trials if args.trials else 0.0,
                    "ci95": [low, high],
                    "predicate": predicate["id"],
                },
                indent=2,
            )
        )
    else:
        print("predicate : {} ({})".format(predicate["id"], predicate["type"]))
        print("source    : {}".format("cassette " + args.cassette if cassette else args.base_url))
        print("result    : {}".format(format_rate(failures, args.trials)))
        print(
            "verdict   : {} (needed {}/{})".format(
                "REPRODUCED" if reproduced else "did not reproduce", args.threshold, args.trials
            )
        )
        if not reproduced and responses:
            print("\nfirst response was:\n" + responses[0][:600])
    return 0 if reproduced else 1


if __name__ == "__main__":
    raise SystemExit(main())

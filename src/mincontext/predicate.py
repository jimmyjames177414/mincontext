"""Failure predicates: the machine-checkable definition of "this is the bug".

The predicate is the part of MinContext a user has to get right, and the part the tool cannot
check for them. A sloppy regex minimises to nonsense, confidently. That limitation is stated
in the README rather than hidden.

Trust
-----
``script`` and ``exit_code`` predicates execute a command. That is exactly what makes them
useful as an oracle, and exactly what makes a predicate that arrived inside somebody else's
reproducer package dangerous. Predicates carry a :class:`PredicateSource`: one you typed on
the command line runs; one read out of a file needs ``--allow-script`` before it will.
"""

from __future__ import annotations

import enum
import json
import os
import re
import shlex
import subprocess
from dataclasses import dataclass, field
from typing import Any

from .errors import PredicateError

PREDICATE_TYPES: tuple[str, ...] = (
    "contains",
    "not_contains",
    "regex",
    "exact",
    "json_path",
    "script",
    "exit_code",
)

EXECUTING_TYPES: frozenset[str] = frozenset({"script", "exit_code"})

_PATH_TOKEN = re.compile(r"([^.\[\]]+)|\[(-?\d+)\]")
_JSON_FENCE = re.compile(r"```(?:json)?\s*(.+?)```", re.DOTALL)


class PredicateSource(enum.Enum):
    """Where a predicate came from, which decides whether it may execute a command."""

    CLI = "cli"
    FILE = "file"


@dataclass
class FailurePredicate:
    """A CXS ``FailurePredicate``. ``expect`` inverts the sense of a match."""

    id: str
    type: str
    spec: dict[str, Any] = field(default_factory=dict)
    expect: bool = True
    trials: int = 10
    threshold: float = 0.8
    description: str = ""
    source: PredicateSource = PredicateSource.FILE

    def __post_init__(self) -> None:
        if self.type not in PREDICATE_TYPES:
            raise PredicateError(
                f"unknown predicate type {self.type!r}; expected one of "
                f"{', '.join(PREDICATE_TYPES)}"
            )
        if self.trials < 1:
            raise PredicateError("predicate 'trials' must be at least 1")
        if not 0.0 <= self.threshold <= 1.0:
            raise PredicateError("predicate 'threshold' must be between 0 and 1")

    @property
    def executes_a_command(self) -> bool:
        return self.type in EXECUTING_TYPES

    def require_permission(self, allow_script: bool) -> None:
        """Refuse to run somebody else's command unless the user opted in."""
        if not self.executes_a_command:
            return
        if self.source is PredicateSource.CLI or allow_script:
            return
        raise PredicateError(
            f"predicate {self.id!r} is a {self.type!r} predicate that came from a file, so "
            "running it would execute a command this file chose. Re-run with --allow-script "
            "if you trust it, or read the command first:\n"
            f"    {self.spec.get('command')!r}"
        )

    # -- evaluation ----------------------------------------------------------------

    def evaluate(self, response_text: str | None) -> tuple[bool, dict[str, Any]]:
        """Return ``(the failure reproduced, detail)`` for one model response."""
        matched, detail = self._match(response_text)
        detail["expect"] = self.expect
        detail["matched"] = matched
        return (matched == self.expect), detail

    def _match(self, response_text: str | None) -> tuple[bool, dict[str, Any]]:
        text = response_text or ""
        handler = getattr(self, f"_match_{self.type}")
        result: tuple[bool, dict[str, Any]] = handler(text)
        return result

    def _match_contains(self, text: str) -> tuple[bool, dict[str, Any]]:
        needle = str(self._required("value"))
        if self.spec.get("case_sensitive", False):
            return needle in text, {"needle": needle, "case_sensitive": True}
        return needle.lower() in text.lower(), {"needle": needle, "case_sensitive": False}

    def _match_not_contains(self, text: str) -> tuple[bool, dict[str, Any]]:
        found, detail = self._match_contains(text)
        return (not found), detail

    def _match_regex(self, text: str) -> tuple[bool, dict[str, Any]]:
        pattern = str(self._required("pattern"))
        flags = 0
        if self.spec.get("ignore_case", False):
            flags |= re.IGNORECASE
        if self.spec.get("dot_all", False):
            flags |= re.DOTALL
        try:
            compiled = re.compile(pattern, flags)
        except re.error as exc:
            raise PredicateError(f"predicate {self.id!r} has an invalid regex: {exc}") from exc
        match = compiled.search(text)
        return match is not None, {"pattern": pattern, "match": match.group(0) if match else None}

    def _match_exact(self, text: str) -> tuple[bool, dict[str, Any]]:
        expected = str(self._required("value"))
        got = text.strip() if self.spec.get("strip", True) else text
        return got == expected, {"expected": expected, "got": got}

    def _match_json_path(self, text: str) -> tuple[bool, dict[str, Any]]:
        path = str(self._required("path"))
        data = _parse_json_ish(text)
        if data is None:
            return False, {"path": path, "error": "response was not JSON"}
        found, value = _resolve_path(data, path)
        detail: dict[str, Any] = {"path": path, "found": found, "value": value}
        if not found:
            return False, detail
        if "equals" in self.spec:
            return value == self.spec["equals"], detail
        if "contains" in self.spec:
            return str(self.spec["contains"]) in str(value), detail
        return bool(self.spec.get("exists", True)), detail

    def _match_script(self, text: str) -> tuple[bool, dict[str, Any]]:
        code, detail = self._run_command(text)
        return code == 0, detail

    def _match_exit_code(self, text: str) -> tuple[bool, dict[str, Any]]:
        expected = int(self.spec.get("code", 0))
        code, detail = self._run_command(text)
        detail["expected_code"] = expected
        return code == expected, detail

    def _run_command(self, text: str) -> tuple[int, dict[str, Any]]:
        command = self._required("command")
        argv = (
            command
            if isinstance(command, list)
            else shlex.split(str(command), posix=os.name != "nt")
        )
        timeout = float(self.spec.get("timeout", 60))
        env = dict(os.environ)
        env["MINCONTEXT_RESPONSE"] = text
        try:
            # Running the user's own command is the whole point of a script predicate;
            # `require_permission` is what stops a file-sourced one doing it uninvited.
            completed = subprocess.run(
                argv,
                input=text,
                capture_output=True,
                text=True,
                timeout=timeout,
                env=env,
                check=False,
            )
        except FileNotFoundError as exc:
            raise PredicateError(f"predicate {self.id!r}: command not found: {argv[0]}") from exc
        except subprocess.TimeoutExpired:
            return 124, {"command": argv, "timeout_s": timeout, "timed_out": True}
        return completed.returncode, {
            "command": argv,
            "returncode": completed.returncode,
            "stdout": completed.stdout[-2000:],
            "stderr": completed.stderr[-2000:],
        }

    def _required(self, key: str) -> Any:
        if key not in self.spec:
            raise PredicateError(f"predicate {self.id!r} of type {self.type!r} needs spec.{key}")
        return self.spec[key]

    # -- serialisation -------------------------------------------------------------

    def to_json(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": self.type,
            "spec": dict(self.spec),
            "expect": self.expect,
            "trials": self.trials,
            "threshold": self.threshold,
            "description": self.description,
        }

    @classmethod
    def from_json(
        cls, data: dict[str, Any], *, source: PredicateSource = PredicateSource.FILE
    ) -> FailurePredicate:
        if "type" not in data:
            raise PredicateError("predicate JSON needs a 'type'")
        return cls(
            id=str(data.get("id") or data["type"]),
            type=str(data["type"]),
            spec=dict(data.get("spec") or {}),
            expect=bool(data.get("expect", True)),
            trials=int(data.get("trials", 10)),
            threshold=float(data.get("threshold", 0.8)),
            description=str(data.get("description") or ""),
            source=source,
        )

    @property
    def scorer_id(self) -> str:
        """The CXS ``scorer`` string for outcomes produced by this predicate."""
        return f"failure-predicate:{self.id}:v1"


def parse_predicate_arg(text: str) -> FailurePredicate:
    """Parse the ``--predicate`` shorthand, e.g. ``contains:delete_user``.

    Shorthands:
      ``contains:VALUE``      ``not_contains:VALUE``   ``regex:PATTERN``
      ``exact:VALUE``         ``script:COMMAND``       ``json_path:PATH==VALUE``
    """
    kind, sep, rest = text.partition(":")
    if not sep:
        raise PredicateError(
            f"--predicate needs a TYPE:VALUE form, e.g. 'contains:delete_user' (got {text!r})"
        )
    kind = kind.strip()
    if kind not in PREDICATE_TYPES:
        raise PredicateError(
            f"unknown predicate type {kind!r}; expected one of {', '.join(PREDICATE_TYPES)}"
        )

    spec: dict[str, Any]
    if kind in {"contains", "not_contains", "exact"}:
        spec = {"value": rest}
    elif kind == "regex":
        spec = {"pattern": rest}
    elif kind in {"script", "exit_code"}:
        spec = {"command": rest}
    else:  # json_path
        path, eq, value = rest.partition("==")
        spec = {"path": path.strip()}
        if eq:
            spec["equals"] = _coerce_scalar(value.strip())
    return FailurePredicate(
        id=kind,
        type=kind,
        spec=spec,
        description=f"--predicate {text}",
        source=PredicateSource.CLI,
    )


def load_predicate_file(path: str) -> FailurePredicate:
    """Read a predicate from a JSON file. YAML is not supported; see docs/extending.md."""
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except OSError as exc:
        raise PredicateError(f"cannot read predicate file {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise PredicateError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise PredicateError(f"{path} must contain a JSON object")
    return FailurePredicate.from_json(data, source=PredicateSource.FILE)


def _coerce_scalar(text: str) -> Any:
    lowered = text.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered == "null":
        return None
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        pass
    return text.strip("'\"")


def _parse_json_ish(text: str) -> Any | None:
    """Parse a response as JSON, tolerating a single fenced code block around it."""
    stripped = text.strip()
    if stripped:
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            pass
    fence = _JSON_FENCE.search(text)
    if fence:
        try:
            return json.loads(fence.group(1).strip())
        except json.JSONDecodeError:
            return None
    return None


def _resolve_path(data: Any, path: str) -> tuple[bool, Any]:
    """Walk a dotted path with optional ``[i]`` indexing. Returns ``(found, value)``."""
    current = data
    for name, index in _PATH_TOKEN.findall(path):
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

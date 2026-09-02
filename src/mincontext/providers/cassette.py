"""Offline replay: recorded responses, or a labelled synthetic model.

Two things live in one file format because they answer the same question ("what would the
model have said?") and differ only in provenance:

``kind: "recorded"``
    Responses captured from a real endpoint, keyed by prompt hash.

``kind: "synthetic"``
    A rule-based stand-in that was never a real model. Useful because a reducer explores
    subsets nobody recorded: an exact-hash cassette cannot answer a prompt it has not seen,
    and there are more subsets than anyone can record.

A synthetic cassette **must** carry a ``label`` saying so, or loading it fails. That is
CXS/SHARED-FOUNDATION D3 enforced in code rather than by convention: a synthetic fixture must
never be presentable as a measured result.

Rules may be probabilistic. The draw is seeded from ``(seed, prompt hash, repeat index)``, so
a cassette run is stochastic across repeats and byte-identical across executions, which is
what lets the offline demo genuinely exercise the M x N oracle.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..cxs import ModelDescriptor
from ..errors import ProviderError
from ..units import RenderedRequest
from . import ProviderResponse, flatten_prompt

CASSETTE_VERSION = "0.1"


@dataclass
class _Choice:
    text: str
    weight: float


@dataclass
class _Rule:
    id: str
    contains: tuple[str, ...]
    not_contains: tuple[str, ...]
    regex: tuple[re.Pattern[str], ...]
    choices: tuple[_Choice, ...]

    def matches(self, prompt: str) -> bool:
        if any(needle not in prompt for needle in self.contains):
            return False
        if any(needle in prompt for needle in self.not_contains):
            return False
        return all(pattern.search(prompt) for pattern in self.regex)


def _parse_choices(raw: Any, where: str) -> tuple[_Choice, ...]:
    if isinstance(raw, str):
        return (_Choice(raw, 1.0),)
    if not isinstance(raw, list) or not raw:
        raise ProviderError(f"cassette {where}: 'responses' must be a non-empty list")
    choices = []
    for entry in raw:
        if isinstance(entry, str):
            choices.append(_Choice(entry, 1.0))
            continue
        if not isinstance(entry, dict) or "text" not in entry:
            raise ProviderError(f"cassette {where}: each response needs a 'text'")
        choices.append(_Choice(str(entry["text"]), float(entry.get("weight", 1.0))))
    total = sum(c.weight for c in choices)
    if total <= 0:
        raise ProviderError(f"cassette {where}: response weights must sum to more than zero")
    return tuple(choices)


class CassetteProvider:
    """Replays a cassette file. No network, no API key, no clock dependence."""

    def __init__(self, data: dict[str, Any], *, seed: int = 0, path: str | None = None) -> None:
        self.name = "cassette"
        self.path = path
        self.seed = seed
        self.calls = 0

        version = data.get("cassette_version")
        if version != CASSETTE_VERSION:
            raise ProviderError(
                f"unsupported cassette_version {version!r}; this build understands "
                f"{CASSETTE_VERSION!r}"
            )
        self.kind = str(data.get("kind", ""))
        if self.kind not in {"recorded", "synthetic"}:
            raise ProviderError("cassette 'kind' must be 'recorded' or 'synthetic'")
        self.label = str(data.get("label") or "")
        if self.kind == "synthetic" and not self.label:
            raise ProviderError(
                "a synthetic cassette must carry a 'label' stating that its responses were "
                "never produced by a real model"
            )

        model = data.get("model") or {"provider": "cassette", "model": "cassette"}
        self._model = ModelDescriptor.from_json(model)
        self._model.provider = "cassette"
        self._model.base_url = None

        exact = data.get("exact") or {}
        if not isinstance(exact, dict):
            raise ProviderError("cassette 'exact' must be an object keyed by prompt sha256")
        self._exact: dict[str, tuple[_Choice, ...]] = {}
        for digest, entry in exact.items():
            payload = entry.get("responses", entry) if isinstance(entry, dict) else entry
            self._exact[str(digest)] = _parse_choices(payload, f"exact[{digest}]")

        self._rules: list[_Rule] = []
        for i, raw_rule in enumerate(data.get("rules") or []):
            when = raw_rule.get("when") or {}
            try:
                patterns = tuple(re.compile(p) for p in when.get("regex", ()))
            except re.error as exc:
                raise ProviderError(f"cassette rules[{i}]: invalid regex: {exc}") from exc
            self._rules.append(
                _Rule(
                    id=str(raw_rule.get("id") or f"rule{i}"),
                    contains=tuple(str(s) for s in when.get("contains", ())),
                    not_contains=tuple(str(s) for s in when.get("not_contains", ())),
                    regex=patterns,
                    choices=_parse_choices(raw_rule.get("responses"), f"rules[{i}]"),
                )
            )

        default = data.get("default")
        if default is None:
            self._default: tuple[_Choice, ...] | None = None
        else:
            payload = default.get("responses", default) if isinstance(default, dict) else default
            self._default = _parse_choices(payload, "default")

    @classmethod
    def from_file(cls, path: str | Path, *, seed: int = 0) -> CassetteProvider:
        file_path = Path(path)
        try:
            data = json.loads(file_path.read_text(encoding="utf-8"))
        except OSError as exc:
            raise ProviderError(f"cannot read cassette {file_path}: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise ProviderError(f"{file_path} is not valid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise ProviderError(f"{file_path} must contain a JSON object")
        return cls(data, seed=seed, path=str(file_path))

    def describe(self) -> ModelDescriptor:
        descriptor = ModelDescriptor.from_json(self._model.to_json())
        descriptor.params = dict(descriptor.params)
        descriptor.params["cassette_kind"] = self.kind
        return descriptor

    def complete(self, request: RenderedRequest, *, repeat_index: int) -> ProviderResponse:
        self.calls += 1
        digest = request.sha256()
        choices = self._exact.get(digest)
        if choices is None:
            prompt = flatten_prompt(request)
            choices = next(
                (rule.choices for rule in self._rules if rule.matches(prompt)), self._default
            )
        if choices is None:
            raise ProviderError(
                f"cassette has no response for prompt {digest[:12]}... and no 'default' entry. "
                "Recorded cassettes cannot answer subsets that were never recorded; use a "
                "synthetic cassette with rules, or add a default."
            )
        choice = self._draw(choices, digest, repeat_index)
        return ProviderResponse(
            text=choice.text,
            usage={"prompt_tokens": request.token_estimate, "completion_tokens": None},
            latency_ms=0,
        )

    def _draw(self, choices: tuple[_Choice, ...], digest: str, repeat_index: int) -> _Choice:
        if len(choices) == 1:
            return choices[0]
        material = f"{self.seed}|{digest}|{repeat_index}".encode()
        # A hash rather than random.Random so the draw depends only on its inputs, never on
        # call order. Two runs that evaluate subsets in a different order still agree.
        word = struct.unpack(">Q", hashlib.sha256(material).digest()[:8])[0]
        position = (word / float(1 << 64)) * sum(c.weight for c in choices)
        running = 0.0
        for choice in choices:
            running += choice.weight
            if position < running:
                return choice
        return choices[-1]

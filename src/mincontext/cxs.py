"""CXS v0.1 objects, as plain dataclasses that serialise to the vendored schemas.

CXS is a *file format*, not a library: nothing here is imported from a sibling project, and
nothing here is exported to one. The schemas in ``schemas/cxs/`` are the contract, and
``tests/test_cxs_conformance.py`` validates a real run against them.
"""

from __future__ import annotations

import datetime as _dt
import secrets
import time
from dataclasses import dataclass, field
from typing import Any

CXS_VERSION = "0.1"

_CROCKFORD = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"

UNIT_KINDS: tuple[str, ...] = (
    "system",
    "instruction",
    "message",
    "document",
    "tool_schema",
    "tool_result",
    "memory",
    "paragraph",
    "sentence",
    "phrase",
    "token",
)


def new_ulid(now_ms: int | None = None, randomness: int | None = None) -> str:
    """A ULID: 48 bits of millisecond timestamp then 80 random bits, Crockford base32.

    Arguments exist so tests can pin the value; production callers pass neither.
    """
    ts = int(time.time() * 1000) if now_ms is None else now_ms
    rand = secrets.randbits(80) if randomness is None else randomness
    value = ((ts & ((1 << 48) - 1)) << 80) | (rand & ((1 << 80) - 1))
    chars = []
    for _ in range(26):
        chars.append(_CROCKFORD[value & 0x1F])
        value >>= 5
    return "".join(reversed(chars))


def utc_now() -> str:
    """RFC 3339 timestamp in UTC, second precision, with a literal ``Z``."""
    return (
        _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    )


@dataclass
class ModelDescriptor:
    """What was asked, precisely enough to re-run it."""

    provider: str
    model: str
    params: dict[str, Any] = field(default_factory=dict)
    base_url: str | None = None
    observed_at: str | None = None

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "provider": self.provider,
            "base_url": self.base_url,
            "model": self.model,
            "params": dict(self.params),
        }
        out["observed_at"] = self.observed_at or utc_now()
        return out

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> ModelDescriptor:
        return cls(
            provider=str(data.get("provider", "openai-compatible")),
            model=str(data.get("model", "")),
            params=dict(data.get("params") or {}),
            base_url=data.get("base_url"),
            observed_at=data.get("observed_at"),
        )

    def cache_identity(self) -> str:
        """The part of the cache key that is not the prompt. Deliberately excludes timestamps."""
        params = sorted((k, repr(v)) for k, v in self.params.items())
        return f"{self.provider}|{self.base_url}|{self.model}|{params}"


@dataclass
class Intervention:
    """A named, reproducible transformation of the context."""

    id: str
    kind: str
    description: str
    deterministic: bool = True
    selector: dict[str, Any] | None = None
    implementation: str | None = None

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "kind": self.kind,
            "description": self.description,
            "deterministic": self.deterministic,
        }
        if self.selector is not None:
            out["selector"] = self.selector
        if self.implementation is not None:
            out["implementation"] = self.implementation
        return out


@dataclass
class Trial:
    """One execution. Raw, never aggregated in place."""

    trial_id: str
    experiment_id: str
    intervention_id: str
    item_id: str
    repeat_index: int
    model: ModelDescriptor
    prompt_sha256: str
    response_text: str | None
    cached: bool
    observed_at: str
    latency_ms: int | None = None
    usage: dict[str, Any] | None = None
    error: str | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "trial_id": self.trial_id,
            "experiment_id": self.experiment_id,
            "intervention_id": self.intervention_id,
            "item_id": self.item_id,
            "repeat_index": self.repeat_index,
            "model": self.model.to_json(),
            "prompt_sha256": self.prompt_sha256,
            "response_text": self.response_text,
            "cached": self.cached,
            "latency_ms": self.latency_ms,
            "usage": self.usage,
            "error": self.error,
            "observed_at": self.observed_at,
        }


@dataclass
class Outcome:
    """The scored result of a trial, kept separate so a run can be re-scored offline."""

    trial_id: str
    scorer: str
    score: float
    passed: bool
    detail: dict[str, Any] | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "trial_id": self.trial_id,
            "scorer": self.scorer,
            "score": self.score,
            "passed": self.passed,
            "detail": self.detail,
        }

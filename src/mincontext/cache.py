"""Content-addressed response cache, backed by SQLite from the standard library.

The correctness trap this module exists to avoid
------------------------------------------------
Caching a *stochastic* model's response and reusing it across repeats silently destroys the
statistics: ten repeats become one sample counted ten times, every rate becomes 0% or 100%,
and the oracle stops being an oracle. So the cache key includes ``repeat_index`` whenever the
run is stochastic, and only omits it when the caller has explicitly declared the run
deterministic. ``tests/test_oracle_cache.py`` fails if that regresses.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from pathlib import Path
from typing import Any

from .cxs import ModelDescriptor
from .providers import ProviderResponse

_SCHEMA = """
CREATE TABLE IF NOT EXISTS responses (
    key        TEXT PRIMARY KEY,
    payload    TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
)
"""


def default_cache_dir() -> Path:
    """``~/.cache/mincontext`` on POSIX, ``%LOCALAPPDATA%\\mincontext\\cache`` on Windows."""
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "mincontext" / "cache"
    xdg = os.environ.get("XDG_CACHE_HOME")
    return (Path(xdg) if xdg else Path.home() / ".cache") / "mincontext"


def cache_key(
    model: ModelDescriptor,
    prompt_sha256: str,
    repeat_index: int,
    *,
    include_repeat: bool,
) -> str:
    """``sha256(provider|model|params|prompt[|repeat])``.

    ``include_repeat`` must be true for any run that is not provably deterministic.
    """
    repeat_part = str(repeat_index) if include_repeat else "-"
    material = f"{model.cache_identity()}|{prompt_sha256}|{repeat_part}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


class ResponseCache:
    """A tiny key/value store. ``enabled=False`` turns every read into a miss."""

    def __init__(self, directory: Path | None = None, *, enabled: bool = True) -> None:
        self.enabled = enabled
        self.hits = 0
        self.misses = 0
        self._connection: sqlite3.Connection | None = None
        self.path: Path | None = None
        if not enabled:
            return
        target = Path(directory) if directory is not None else default_cache_dir()
        target.mkdir(parents=True, exist_ok=True)
        self.path = target / "responses.sqlite3"
        self._connection = sqlite3.connect(str(self.path), timeout=30.0)
        self._connection.execute(_SCHEMA)
        self._connection.commit()

    def get(self, key: str) -> ProviderResponse | None:
        if self._connection is None:
            self.misses += 1
            return None
        row = self._connection.execute(
            "SELECT payload FROM responses WHERE key = ?", (key,)
        ).fetchone()
        if row is None:
            self.misses += 1
            return None
        self.hits += 1
        payload: dict[str, Any] = json.loads(row[0])
        return ProviderResponse(
            text=str(payload.get("text", "")),
            usage=payload.get("usage"),
            latency_ms=None,
        )

    def put(self, key: str, response: ProviderResponse) -> None:
        if self._connection is None:
            return
        payload = json.dumps({"text": response.text, "usage": response.usage})
        self._connection.execute(
            "INSERT OR REPLACE INTO responses (key, payload) VALUES (?, ?)", (key, payload)
        )
        self._connection.commit()

    def close(self) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    def __enter__(self) -> ResponseCache:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

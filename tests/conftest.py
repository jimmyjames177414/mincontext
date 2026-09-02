"""Shared fixtures and builders.

Nothing here touches the network, and nothing here needs an API key. Every "model" in the
suite is either a plain Python function or a cassette file.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import pytest

from mincontext.trace import Trace, from_native
from mincontext.units import ContextTree

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_DIR = REPO_ROOT / "examples" / "poisoned_rag"
SCHEMA_DIR = REPO_ROOT / "schemas"


def native_trace(
    *,
    documents: Iterable[tuple[str, str]] = (),
    system: str | None = None,
    messages: Iterable[dict[str, Any]] = (),
    tools: Iterable[dict[str, Any]] = (),
    tool_results: Iterable[dict[str, Any]] = (),
    memory: Iterable[str] = (),
    question: str | None = "What is the status?",
    trace_id: str = "test-trace",
) -> Trace:
    """Build a native-format trace in memory."""
    data: dict[str, Any] = {
        "mincontext_trace_version": "0.1",
        "id": trace_id,
        "system": system,
        "messages": list(messages),
        "documents": [{"id": doc_id, "title": doc_id, "text": text} for doc_id, text in documents],
        "tools": list(tools),
        "tool_results": list(tool_results),
        "memory": [{"id": f"mem.{i}", "text": text} for i, text in enumerate(memory)],
        "question": question,
        "model": {"provider": "mock", "model": "test", "params": {"temperature": 0.0}},
    }
    return from_native(data, source_name="test-trace.json")


def marker_tree(unit_ids: Iterable[str], *, question: str = "Q?") -> ContextTree:
    """A tree of one-sentence documents, each carrying a unique ``[[id]]`` marker.

    Lets a fake model decide what to answer purely from which markers reached the prompt,
    which is how the reduction tests describe a failure landscape without a model.
    """
    documents = [
        (unit_id, f"Document {unit_id} says [[{unit_id}]] and nothing else.")
        for unit_id in unit_ids
    ]
    return native_trace(documents=documents, question=question).tree


def present_markers(prompt: str, unit_ids: Iterable[str]) -> frozenset[str]:
    return frozenset(unit_id for unit_id in unit_ids if f"[[{unit_id}]]" in prompt)


def bernoulli(probability: float, *parts: object) -> bool:
    """A coin flip that depends only on its inputs, so a whole experiment is reproducible."""
    material = "|".join(str(part) for part in parts).encode("utf-8")
    draw = int.from_bytes(hashlib.sha256(material).digest()[:8], "big") / float(1 << 64)
    return draw < probability


@pytest.fixture
def example_trace_path() -> Path:
    return EXAMPLE_DIR / "trace.json"


@pytest.fixture
def example_cassette_path() -> Path:
    return EXAMPLE_DIR / "cassette.json"


@pytest.fixture
def example_predicate_path() -> Path:
    return EXAMPLE_DIR / "predicate.json"


@pytest.fixture(scope="session")
def demo_run(tmp_path_factory: pytest.TempPathFactory) -> Iterator[dict[str, Any]]:
    """Run the offline demo once and share the output with every test that needs it."""
    from mincontext.cli import main

    out_dir = tmp_path_factory.mktemp("demo")
    package_dir = out_dir / "reproducer"
    results_root = out_dir / "results"
    stdout = out_dir / "stdout.json"
    with stdout.open("w", encoding="utf-8") as handle:
        code = main(
            [
                "reduce",
                str(EXAMPLE_DIR / "trace.json"),
                "--predicate-file",
                str(EXAMPLE_DIR / "predicate.json"),
                "--cassette",
                str(EXAMPLE_DIR / "cassette.json"),
                "--out",
                str(package_dir),
                "--results-dir",
                str(results_root),
                "--cache-dir",
                str(out_dir / "cache"),
                "--json",
            ],
            out=handle,
        )
    report = json.loads(stdout.read_text(encoding="utf-8"))
    yield {
        "exit_code": code,
        "report": report,
        "package": package_dir,
        "results": Path(report["results"]),
    }

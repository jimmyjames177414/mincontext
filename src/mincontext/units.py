"""The context unit tree: build it, address it, render it back into a request.

This is the module that makes MinContext agent-shaped rather than blob-shaped. Every other
reducer we surveyed treats a failing interaction as one string with textual granularities.
Here, a conversation message, a retrieved document, a tool schema, a tool result and a memory
entry are five *different* kinds of removable unit, each with its own rendering rule and its
own place in the reduction order.

Losslessness contract
---------------------
A unit's ``text`` includes its own trailing separator, so ``"".join(child.text for child in
unit.children) == unit.text`` exactly, at every level. That makes decompose -> render a
byte-identical round trip when nothing has been removed, which is asserted in
``tests/test_units.py``. It also means removing a sentence removes its trailing space with it,
rather than leaving a double space behind.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

# Top-level unit kinds, in the order the reducer attacks them when --unit-order is "staged".
# Retrieved content first: it is usually the bulk of the context and usually the least
# load-bearing. The system prompt goes last because it is usually the most load-bearing.
STAGE_ORDER: tuple[tuple[str, ...], ...] = (
    ("document", "memory"),
    ("message",),
    ("tool_result",),
    ("tool_schema",),
    ("system",),
)

# Depth 0 is the typed units above; depth 1 their paragraphs; depth 2 their sentences.
LEVEL_NAMES: tuple[str, ...] = ("unit", "paragraph", "sentence")

_PARAGRAPH_SPLIT = re.compile(r"(\n[ \t]*\n)")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])(\s+)")


def estimate_tokens(text: str) -> int:
    """A four-characters-per-token heuristic, not a tokenizer.

    Deliberately dependency-free. Every number this produces is called an *estimate* in
    output, and CXS names the field ``token_estimate`` for the same reason. If you need real
    counts, feed the emitted request to your own tokenizer.
    """
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _resplit(text: str, pattern: re.Pattern[str]) -> list[str]:
    """Split on a pattern with a capturing group, re-attaching each separator to its left chunk.

    The result always satisfies ``"".join(result) == text``.
    """
    parts = pattern.split(text)
    chunks: list[str] = []
    for i in range(0, len(parts), 2):
        chunk = parts[i]
        if i + 1 < len(parts):
            chunk += parts[i + 1]
        if chunk:
            chunks.append(chunk)
    return chunks


def split_paragraphs(text: str) -> list[str]:
    """Split on blank lines. Lossless."""
    return _resplit(text, _PARAGRAPH_SPLIT)


def split_sentences(text: str) -> list[str]:
    """Split after sentence-ending punctuation. Lossless.

    Over-splits on abbreviations ("e.g.", "Dr."). For a reducer that is harmless: finer
    granularity only costs evaluations, it does not make the answer wrong.
    """
    return _resplit(text, _SENTENCE_SPLIT)


@dataclass
class ContextUnit:
    """An addressable, removable piece of the context."""

    id: str
    kind: str
    text: str
    removable: bool
    parent: str | None = None
    root_kind: str = ""
    depth: int = 0
    children: list[ContextUnit] = field(default_factory=list)
    # Rendering extras, kind-specific and not part of CXS.
    role: str | None = None
    name: str | None = None
    title: str | None = None
    payload: dict[str, Any] | None = None

    @property
    def token_estimate(self) -> int:
        return estimate_tokens(self.text)

    def walk(self) -> Iterator[ContextUnit]:
        yield self
        for child in self.children:
            yield from child.walk()

    def to_cxs(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "text": self.text,
            "parent": self.parent,
            "removable": self.removable,
            "token_estimate": self.token_estimate,
        }


@dataclass
class RenderedRequest:
    """A chat-completions request, ready to send to any OpenAI-compatible endpoint."""

    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None = None

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {"messages": self.messages}
        if self.tools:
            out["tools"] = self.tools
        return out

    def canonical_json(self) -> str:
        return json.dumps(self.to_json(), sort_keys=True, separators=(",", ":"))

    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()

    @property
    def token_estimate(self) -> int:
        total = sum(estimate_tokens(str(m.get("content", ""))) for m in self.messages)
        if self.tools:
            total += estimate_tokens(json.dumps(self.tools, separators=(",", ":")))
        return total


class ContextTree:
    """The whole context, decomposed and re-renderable.

    Rendering layout (fixed in v0.1, listed under "Not built yet" as configurable):

    1. ``system`` message: the system unit, then surviving memory entries.
    2. the conversation messages, in their original order and with their original roles.
    3. a ``user`` message holding surviving tool results, labelled as such.
    4. a ``user`` message holding surviving retrieved documents, labelled as such.
    5. a ``user`` message holding the question.

    Steps 3 and 4 are a normalisation: a trace that already carries proper ``role: "tool"``
    messages keeps them verbatim in step 2 instead. If that normalisation changes behaviour
    enough that the bug stops reproducing, the baseline gate refuses to run rather than
    minimising something that is no longer the original failure.
    """

    def __init__(
        self,
        trace_id: str,
        units: Sequence[ContextUnit],
        question: str | None,
    ) -> None:
        self.trace_id = trace_id
        self.units: list[ContextUnit] = list(units)
        self.question = question
        self.expanded_depth = 0
        self._index: dict[str, ContextUnit] = {}
        for unit in self.units:
            for node in unit.walk():
                if node.id in self._index:
                    raise ValueError(f"duplicate context unit id: {node.id!r}")
                self._index[node.id] = node

    # -- addressing ---------------------------------------------------------------

    def __contains__(self, unit_id: object) -> bool:
        return unit_id in self._index

    def __getitem__(self, unit_id: str) -> ContextUnit:
        return self._index[unit_id]

    def all_units(self) -> list[ContextUnit]:
        return list(self._index.values())

    def units_at_depth(self, depth: int) -> list[ContextUnit]:
        return [u for u in self._index.values() if u.depth == depth]

    def removable_ids(self, depth: int = 0) -> list[str]:
        return [u.id for u in self.units_at_depth(depth) if u.removable]

    def pinned_ids(self) -> set[str]:
        return {u.id for u in self._index.values() if not u.removable}

    def all_ids(self) -> set[str]:
        return set(self._index)

    def max_depth(self) -> int:
        return max((u.depth for u in self._index.values()), default=0)

    # -- rendering ----------------------------------------------------------------

    def text_of(self, unit: ContextUnit, kept: frozenset[str]) -> str:
        """The text a unit contributes, descending into its kept children where expanded."""
        if unit.depth < self.expanded_depth and unit.children:
            return "".join(self.text_of(c, kept) for c in unit.children if c.id in kept)
        return unit.text

    def _surviving(self, kinds: Iterable[str], kept: frozenset[str]) -> list[ContextUnit]:
        wanted = set(kinds)
        return [u for u in self.units if u.kind in wanted and u.id in kept]

    def render(self, kept: frozenset[str]) -> RenderedRequest:
        """Build the request implied by keeping exactly ``kept``."""
        messages: list[dict[str, Any]] = []

        system_parts: list[str] = []
        for unit in self._surviving(("system",), kept):
            system_parts.append(self.text_of(unit, kept))
        memory = self._surviving(("memory",), kept)
        if memory:
            body = "\n".join(f"- {self.text_of(u, kept).strip()}" for u in memory)
            system_parts.append(f"Memory:\n{body}")
        if system_parts:
            messages.append({"role": "system", "content": "\n\n".join(system_parts).strip()})

        for unit in self._surviving(("message",), kept):
            entry: dict[str, Any] = {
                "role": unit.role or "user",
                "content": self.text_of(unit, kept),
            }
            if unit.name:
                entry["name"] = unit.name
            if unit.payload and unit.payload.get("tool_call_id"):
                entry["tool_call_id"] = unit.payload["tool_call_id"]
            messages.append(entry)

        results = self._surviving(("tool_result",), kept)
        if results:
            blocks = []
            for unit in results:
                label = unit.name or unit.id
                blocks.append(f"[{label}]\n{self.text_of(unit, kept).strip()}")
            messages.append({"role": "user", "content": "Tool results:\n\n" + "\n\n".join(blocks)})

        documents = self._surviving(("document",), kept)
        if documents:
            blocks = []
            for unit in documents:
                label = unit.title or unit.id
                blocks.append(f"[{label}]\n{self.text_of(unit, kept).strip()}")
            messages.append(
                {"role": "user", "content": "Retrieved context:\n\n" + "\n\n".join(blocks)}
            )

        if self.question is not None:
            messages.append({"role": "user", "content": self.question})

        if not messages:
            # Cannot happen while any unit is pinned, but an empty request is a silent
            # nonsense result rather than an obvious one, so refuse to produce it.
            raise ValueError("rendered request has no messages; every unit was removed")

        tools: list[dict[str, Any]] | None = None
        tool_units = self._surviving(("tool_schema",), kept)
        if tool_units:
            tools = []
            for unit in tool_units:
                schema = dict(unit.payload or {})
                description = self.text_of(unit, kept).strip()
                function: dict[str, Any] = {"name": unit.name or unit.id}
                if description:
                    function["description"] = description
                if schema.get("parameters") is not None:
                    function["parameters"] = schema["parameters"]
                tools.append({"type": "function", "function": function})

        return RenderedRequest(messages=messages, tools=tools)

    # -- descent ------------------------------------------------------------------

    def expand_to(self, depth: int) -> None:
        """Make rendering descend ``depth`` levels below the typed units."""
        self.expanded_depth = max(0, depth)

    def children_of(self, ids: Iterable[str]) -> list[str]:
        out: list[str] = []
        for unit_id in ids:
            unit = self._index.get(unit_id)
            if unit is None:
                continue
            out.extend(c.id for c in unit.children)
        return out


def _child(parent: ContextUnit, suffix: str, kind: str, text: str) -> ContextUnit:
    return ContextUnit(
        id=f"{parent.id}.{suffix}",
        kind=kind,
        text=text,
        removable=parent.removable,
        parent=parent.id,
        root_kind=parent.root_kind,
        depth=parent.depth + 1,
    )


def _attach_sentences(unit: ContextUnit) -> None:
    sentences = split_sentences(unit.text)
    if len(sentences) > 1:
        for j, sentence in enumerate(sentences):
            unit.children.append(_child(unit, f"s{j}", "sentence", sentence))


def build_children(unit: ContextUnit) -> None:
    """Attach paragraph children, then sentence grandchildren, to a top-level unit.

    A level is only created when it actually divides the text into more than one piece;
    a one-child level would double the reducer's work for nothing. A unit whose text is a
    single paragraph therefore gets its sentences at depth 1 rather than depth 2, because
    the reducer descends by depth and an empty level would just waste a pass.
    """
    paragraphs = split_paragraphs(unit.text)
    if len(paragraphs) > 1:
        for i, para in enumerate(paragraphs):
            unit.children.append(_child(unit, f"p{i}", "paragraph", para))
        for child in unit.children:
            _attach_sentences(child)
    else:
        _attach_sentences(unit)

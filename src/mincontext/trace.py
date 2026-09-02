"""Loading a failing interaction into a :class:`~mincontext.units.ContextTree`.

Two loaders, deliberately. The native format (``schemas/mincontext-trace.schema.json``) is
what you write when you know which parts of your context are documents, tools, tool results
and memory. The OpenAI ``messages`` loader is what you use when all you have is the request
body you already send, and it is the zero-effort on-ramp.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .cxs import ModelDescriptor
from .errors import TraceLoadError
from .units import ContextTree, ContextUnit, build_children

TRACE_VERSION = "0.1"


class Trace:
    """A loaded failing interaction, plus everything needed to describe it in a manifest."""

    def __init__(
        self,
        trace_id: str,
        tree: ContextTree,
        model: ModelDescriptor,
        *,
        description: str = "",
        predicate: dict[str, Any] | None = None,
        source_name: str = "<memory>",
        source_sha256: str = "",
        source_format: str = "mincontext",
    ) -> None:
        self.id = trace_id
        self.tree = tree
        self.model = model
        self.description = description
        self.predicate = predicate
        self.source_name = source_name
        self.source_sha256 = source_sha256 or hashlib.sha256(b"").hexdigest()
        self.source_format = source_format


def _text_content(raw: Any, where: str) -> str:
    """Accept a plain string, or OpenAI's list-of-parts if every part is text."""
    if isinstance(raw, str):
        return raw
    if raw is None:
        return ""
    if isinstance(raw, list):
        pieces: list[str] = []
        for part in raw:
            if isinstance(part, dict) and part.get("type") == "text":
                pieces.append(str(part.get("text", "")))
            else:
                raise TraceLoadError(
                    f"{where}: only text content is supported in v0.1 "
                    f"(found a {part.get('type', type(part).__name__)!r} part)"
                )
        return "".join(pieces)
    raise TraceLoadError(f"{where}: content must be a string or a list of text parts")


def _mk(
    unit_id: str,
    kind: str,
    text: str,
    *,
    removable: bool,
    role: str | None = None,
    name: str | None = None,
    title: str | None = None,
    payload: dict[str, Any] | None = None,
) -> ContextUnit:
    unit = ContextUnit(
        id=unit_id,
        kind=kind,
        text=text,
        removable=removable,
        parent=None,
        root_kind=kind,
        depth=0,
        role=role,
        name=name,
        title=title,
        payload=payload,
    )
    build_children(unit)
    return unit


def _pin_last_user_message(units: list[ContextUnit]) -> None:
    """With no explicit question, the last user turn is what the model was actually asked."""
    for unit in reversed(units):
        if unit.kind == "message" and unit.role == "user":
            unit.removable = False
            for node in unit.walk():
                node.removable = False
            return


def from_native(data: dict[str, Any], *, source_name: str = "<memory>") -> Trace:
    """Build a trace from MinContext's own JSON format."""
    version = data.get("mincontext_trace_version")
    if version != TRACE_VERSION:
        raise TraceLoadError(
            f"unsupported mincontext_trace_version {version!r}; this build understands "
            f"{TRACE_VERSION!r}"
        )

    units: list[ContextUnit] = []

    system_text = data.get("system")
    if system_text:
        units.append(
            _mk(
                "system",
                "system",
                _text_content(system_text, "system"),
                removable=bool(data.get("system_removable", True)),
            )
        )

    for i, message in enumerate(data.get("messages") or []):
        if not isinstance(message, dict):
            raise TraceLoadError(f"messages[{i}] is not an object")
        units.append(
            _mk(
                str(message.get("id") or f"msg.{i}"),
                "message",
                _text_content(message.get("content"), f"messages[{i}]"),
                removable=bool(message.get("removable", True)),
                role=str(message.get("role", "user")),
                name=message.get("name"),
                payload=(
                    {"tool_call_id": message["tool_call_id"]}
                    if message.get("tool_call_id")
                    else None
                ),
            )
        )

    for i, result in enumerate(data.get("tool_results") or []):
        units.append(
            _mk(
                str(result.get("id") or f"toolres.{i}"),
                "tool_result",
                _text_content(result.get("content"), f"tool_results[{i}]"),
                removable=bool(result.get("removable", True)),
                name=result.get("name"),
                payload={"tool_call_id": result["tool_call_id"]}
                if result.get("tool_call_id")
                else None,
            )
        )

    for i, document in enumerate(data.get("documents") or []):
        units.append(
            _mk(
                str(document.get("id") or f"doc.{i}"),
                "document",
                _text_content(document.get("text"), f"documents[{i}]"),
                removable=bool(document.get("removable", True)),
                title=document.get("title"),
            )
        )

    for i, entry in enumerate(data.get("memory") or []):
        units.append(
            _mk(
                str(entry.get("id") or f"mem.{i}"),
                "memory",
                _text_content(entry.get("text"), f"memory[{i}]"),
                removable=bool(entry.get("removable", True)),
            )
        )

    for i, tool in enumerate(data.get("tools") or []):
        name = str(tool.get("name") or f"tool{i}")
        units.append(
            _mk(
                f"tool.{name}",
                "tool_schema",
                str(tool.get("description") or ""),
                removable=bool(tool.get("removable", True)),
                name=name,
                payload={"parameters": tool.get("parameters")},
            )
        )

    question = data.get("question")
    if question is None:
        _pin_last_user_message(units)

    trace_id = str(data.get("id") or Path(source_name).stem or "trace")
    tree = ContextTree(trace_id, units, question)
    _reject_nothing_to_reduce(tree)

    model_data = data.get("model") or {}
    return Trace(
        trace_id,
        tree,
        ModelDescriptor.from_json(model_data),
        description=str(data.get("description") or ""),
        predicate=data.get("predicate"),
        source_name=source_name,
        source_format="mincontext",
    )


def from_openai_messages(data: Any, *, source_name: str = "<memory>") -> Trace:
    """Build a trace from an OpenAI-format request body, or a bare ``messages`` list.

    Everything arrives as a ``message`` unit with its original role preserved, because that
    is all the format tells us. To get documents, tool results and memory treated as their
    own kinds, convert to the native format first; ``mincontext show`` will tell you what it
    inferred either way.
    """
    if isinstance(data, list):
        body: dict[str, Any] = {"messages": data}
    elif isinstance(data, dict):
        body = data
    else:
        raise TraceLoadError("expected a JSON object or a list of messages")

    raw_messages = body.get("messages")
    if not isinstance(raw_messages, list) or not raw_messages:
        raise TraceLoadError("no 'messages' array found")

    units: list[ContextUnit] = []
    system_seen = False
    for i, message in enumerate(raw_messages):
        if not isinstance(message, dict):
            raise TraceLoadError(f"messages[{i}] is not an object")
        role = str(message.get("role", "user"))
        text = _text_content(message.get("content"), f"messages[{i}]")
        if role == "system" and not system_seen:
            system_seen = True
            units.append(_mk("system", "system", text, removable=True))
            continue
        units.append(
            _mk(
                f"msg.{i}",
                "message",
                text,
                removable=True,
                role=role,
                name=message.get("name"),
                payload=(
                    {"tool_call_id": message["tool_call_id"]}
                    if message.get("tool_call_id")
                    else None
                ),
            )
        )

    for i, tool in enumerate(body.get("tools") or []):
        function = tool.get("function") if isinstance(tool, dict) else None
        if not isinstance(function, dict):
            raise TraceLoadError(f"tools[{i}] is not an OpenAI function tool")
        name = str(function.get("name") or f"tool{i}")
        units.append(
            _mk(
                f"tool.{name}",
                "tool_schema",
                str(function.get("description") or ""),
                removable=True,
                name=name,
                payload={"parameters": function.get("parameters")},
            )
        )

    # The final user turn is the request itself, so it is pinned rather than reduced.
    question: str | None = None
    for unit in reversed(units):
        if unit.kind == "message" and unit.role == "user":
            question = unit.text
            units.remove(unit)
            break

    trace_id = Path(source_name).stem or "trace"
    tree = ContextTree(trace_id, units, question)
    _reject_nothing_to_reduce(tree)

    model_data: dict[str, Any] = {"provider": "openai-compatible", "model": body.get("model", "")}
    params = {k: body[k] for k in ("temperature", "top_p", "max_tokens", "seed") if k in body}
    model_data["params"] = params
    return Trace(
        trace_id,
        tree,
        ModelDescriptor.from_json(model_data),
        source_name=source_name,
        source_format="openai-messages",
    )


def _reject_nothing_to_reduce(tree: ContextTree) -> None:
    if not tree.units:
        raise TraceLoadError(
            "this trace holds nothing but the question, so there is no context to reduce"
        )
    if not tree.removable_ids(0):
        raise TraceLoadError(
            "every context unit is pinned as non-removable, so there is nothing to reduce"
        )


def load_trace(path: str | Path) -> Trace:
    """Read a trace file and sniff its format."""
    file_path = Path(path)
    try:
        raw = file_path.read_bytes()
    except OSError as exc:
        raise TraceLoadError(f"cannot read {file_path}: {exc}") from exc

    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TraceLoadError(f"{file_path} is not valid JSON: {exc}") from exc

    digest = hashlib.sha256(raw).hexdigest()
    name = file_path.name

    if isinstance(data, dict) and "mincontext_trace_version" in data:
        trace = from_native(data, source_name=name)
    elif isinstance(data, list) or (isinstance(data, dict) and "messages" in data):
        trace = from_openai_messages(data, source_name=name)
    else:
        raise TraceLoadError(
            f"{file_path}: unrecognised trace format. Expected either a "
            "'mincontext_trace_version' key or an OpenAI-style 'messages' array."
        )
    trace.source_sha256 = digest
    return trace

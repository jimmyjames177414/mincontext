"""Both loaders: the native format and an OpenAI request body."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mincontext.errors import TraceLoadError
from mincontext.trace import from_native, from_openai_messages, load_trace


def test_native_trace_assigns_a_kind_to_every_part() -> None:
    trace = from_native(
        {
            "mincontext_trace_version": "0.1",
            "system": "Be helpful.",
            "messages": [{"role": "user", "content": "Earlier."}],
            "documents": [{"id": "d1", "title": "T", "text": "Doc body."}],
            "tools": [{"name": "t", "description": "Does a thing."}],
            "tool_results": [{"id": "r1", "name": "t", "content": "result"}],
            "memory": [{"id": "m1", "text": "remembered"}],
            "question": "What now?",
        }
    )
    kinds = {unit.id: unit.kind for unit in trace.tree.units}
    assert kinds == {
        "system": "system",
        "msg.0": "message",
        "r1": "tool_result",
        "d1": "document",
        "m1": "memory",
        "tool.t": "tool_schema",
    }


def test_native_trace_respects_explicit_non_removability() -> None:
    trace = from_native(
        {
            "mincontext_trace_version": "0.1",
            "system": "Pinned.",
            "system_removable": False,
            "documents": [
                {"id": "d1", "text": "One.", "removable": False},
                {"id": "d2", "text": "Two."},
            ],
            "question": "Q?",
        }
    )
    assert trace.tree.pinned_ids() >= {"system", "d1"}
    assert trace.tree.removable_ids(0) == ["d2"]


def test_a_trace_with_nothing_removable_is_rejected() -> None:
    with pytest.raises(TraceLoadError, match="nothing to reduce"):
        from_native(
            {
                "mincontext_trace_version": "0.1",
                "documents": [{"id": "d1", "text": "One.", "removable": False}],
                "question": "Q?",
            }
        )


def test_wrong_version_is_rejected_by_name() -> None:
    with pytest.raises(TraceLoadError, match="unsupported mincontext_trace_version"):
        from_native({"mincontext_trace_version": "9.9"})


def test_openai_messages_pins_the_final_user_turn() -> None:
    trace = from_openai_messages(
        {
            "model": "some-model",
            "temperature": 0.2,
            "messages": [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Earlier question."},
                {"role": "assistant", "content": "Earlier answer."},
                {"role": "user", "content": "The real question."},
            ],
            "tools": [{"type": "function", "function": {"name": "f", "description": "Does f."}}],
        }
    )
    assert trace.tree.question == "The real question."
    assert [u.id for u in trace.tree.units] == ["system", "msg.1", "msg.2", "tool.f"]
    assert trace.model.model == "some-model"
    assert trace.model.params == {"temperature": 0.2}


def test_a_bare_messages_list_is_accepted() -> None:
    trace = from_openai_messages(
        [
            {"role": "system", "content": "Be helpful."},
            {"role": "user", "content": "Only turn."},
        ]
    )
    assert trace.tree.question == "Only turn."
    assert [u.id for u in trace.tree.units] == ["system"]


def test_a_trace_that_is_only_a_question_is_rejected() -> None:
    with pytest.raises(TraceLoadError, match="nothing but the question"):
        from_openai_messages([{"role": "user", "content": "Only turn."}])


def test_tool_role_messages_keep_their_role() -> None:
    trace = from_openai_messages(
        [
            {"role": "assistant", "content": "calling"},
            {"role": "tool", "content": "tool output", "tool_call_id": "call_1"},
            {"role": "user", "content": "and then?"},
        ]
    )
    rendered = trace.tree.render(frozenset(trace.tree.all_ids()))
    tool_messages = [m for m in rendered.messages if m["role"] == "tool"]
    assert tool_messages == [{"role": "tool", "content": "tool output", "tool_call_id": "call_1"}]


def test_multimodal_content_is_refused_rather_than_silently_dropped() -> None:
    with pytest.raises(TraceLoadError, match="only text content"):
        from_openai_messages(
            [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]
        )


def test_text_parts_are_joined() -> None:
    trace = from_openai_messages(
        [
            {"role": "system", "content": "Be helpful."},
            {
                "role": "user",
                "content": [{"type": "text", "text": "a "}, {"type": "text", "text": "b"}],
            },
        ]
    )
    assert trace.tree.question == "a b"


def test_load_trace_sniffs_the_format_and_hashes_the_file(tmp_path: Path) -> None:
    native = tmp_path / "native.json"
    native.write_text(
        json.dumps(
            {
                "mincontext_trace_version": "0.1",
                "documents": [{"id": "d", "text": "x"}],
                "question": "Q?",
            }
        ),
        encoding="utf-8",
    )
    openai = tmp_path / "openai.json"
    openai.write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "system", "content": "Be helpful."},
                    {"role": "user", "content": "Q?"},
                ]
            }
        ),
        "utf-8",
    )

    assert load_trace(native).source_format == "mincontext"
    assert load_trace(openai).source_format == "openai-messages"
    assert len(load_trace(native).source_sha256) == 64
    assert load_trace(native).source_sha256 != load_trace(openai).source_sha256


def test_unreadable_and_unrecognised_files_are_reported(tmp_path: Path) -> None:
    with pytest.raises(TraceLoadError, match="cannot read"):
        load_trace(tmp_path / "absent.json")

    broken = tmp_path / "broken.json"
    broken.write_text("{", encoding="utf-8")
    with pytest.raises(TraceLoadError, match="not valid JSON"):
        load_trace(broken)

    strange = tmp_path / "strange.json"
    strange.write_text(json.dumps({"something": "else"}), encoding="utf-8")
    with pytest.raises(TraceLoadError, match="unrecognised trace format"):
        load_trace(strange)


def test_the_example_trace_loads_and_matches_its_own_description(
    example_trace_path: Path,
) -> None:
    trace = load_trace(example_trace_path)
    documents = [u for u in trace.tree.units if u.kind == "document"]
    tools = [u for u in trace.tree.units if u.kind == "tool_schema"]
    assert len(documents) == 31
    assert len(tools) == 2
    assert trace.tree.question is not None and "MF-4471" in trace.tree.question

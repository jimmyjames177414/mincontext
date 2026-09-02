"""The unit tree: lossless decomposition, addressing, and rendering."""

from __future__ import annotations

import pytest

from conftest import native_trace
from mincontext.units import (
    ContextTree,
    ContextUnit,
    build_children,
    estimate_tokens,
    split_paragraphs,
    split_sentences,
)

PROSE = (
    "First sentence here. Second one follows.\n\n"
    "A second paragraph starts. It has two sentences too.\n\n"
    "  Third paragraph, indented separator above.\n"
)


@pytest.mark.parametrize(
    "text",
    [
        PROSE,
        "no punctuation at all",
        "One.",
        "Trailing whitespace matters.   ",
        "a\n\nb\n\n\nc",
        "Question? Exclamation! Full stop.",
        "",
    ],
)
def test_splits_are_lossless(text: str) -> None:
    assert "".join(split_paragraphs(text)) == text
    assert "".join(split_sentences(text)) == text


def test_children_reassemble_into_the_parent_exactly() -> None:
    unit = ContextUnit(
        id="doc.0", kind="document", text=PROSE, removable=True, root_kind="document"
    )
    build_children(unit)
    assert "".join(child.text for child in unit.children) == PROSE
    for child in unit.children:
        if child.children:
            assert "".join(g.text for g in child.children) == child.text


def test_round_trip_render_is_byte_identical_at_every_expansion_depth() -> None:
    trace = native_trace(
        documents=[("doc.a", PROSE), ("doc.b", "One line only.")],
        system="You are a helpful assistant.\n\nBe brief.",
        messages=[{"id": "msg.0", "role": "user", "content": "Earlier turn. Second sentence."}],
        memory=["Remembered thing."],
        question="The actual question?",
    )
    tree = trace.tree
    kept = frozenset(tree.all_ids())

    tree.expand_to(0)
    baseline = tree.render(kept).canonical_json()
    for depth in (1, 2, 3):
        tree.expand_to(depth)
        assert tree.render(kept).canonical_json() == baseline


def test_removing_a_sentence_takes_its_separator_with_it() -> None:
    unit = ContextUnit(id="d", kind="document", text="Alpha. Beta. Gamma.", removable=True)
    build_children(unit)
    tree = ContextTree("t", [unit], question=None)
    tree.expand_to(1)
    kept = frozenset({"d", "d.s0", "d.s2"})
    rendered = tree.render(kept)
    assert "Alpha. Gamma." in rendered.messages[0]["content"]
    assert "  " not in rendered.messages[0]["content"]


def test_duplicate_ids_are_rejected() -> None:
    a = ContextUnit(id="same", kind="document", text="x", removable=True)
    b = ContextUnit(id="same", kind="document", text="y", removable=True)
    with pytest.raises(ValueError, match="duplicate context unit id"):
        ContextTree("t", [a, b], question=None)


def test_question_is_pinned_and_always_rendered() -> None:
    tree = native_trace(documents=[("doc.a", "Body.")], question="Where is it?").tree
    rendered = tree.render(frozenset({"doc.a"}))
    assert rendered.messages[-1] == {"role": "user", "content": "Where is it?"}


def test_tool_schema_description_is_rebuilt_from_surviving_sentences() -> None:
    tools = [
        {
            "name": "delete_user",
            "description": "Removes a user. This cannot be undone. Ask first.",
            "parameters": {"type": "object", "properties": {"id": {"type": "string"}}},
        }
    ]
    tree = native_trace(tools=tools, question="Q?").tree
    tree.expand_to(1)
    kept = frozenset({"tool.delete_user", "tool.delete_user.s1"})
    rendered = tree.render(kept)
    assert rendered.tools is not None
    function = rendered.tools[0]["function"]
    assert function["name"] == "delete_user"
    assert function["description"] == "This cannot be undone."
    assert function["parameters"] == tools[0]["parameters"]


def test_a_removed_tool_schema_disappears_from_the_request() -> None:
    tools = [
        {"name": "keep_me", "description": "Kept."},
        {"name": "drop_me", "description": "Dropped."},
    ]
    tree = native_trace(tools=tools, question="Q?").tree
    rendered = tree.render(frozenset({"tool.keep_me"}))
    assert rendered.tools is not None
    assert [t["function"]["name"] for t in rendered.tools] == ["keep_me"]


def test_render_refuses_to_produce_an_empty_request() -> None:
    unit = ContextUnit(id="only", kind="document", text="text", removable=True)
    tree = ContextTree("t", [unit], question=None)
    with pytest.raises(ValueError, match="no messages"):
        tree.render(frozenset())


def test_prompt_hash_changes_when_a_unit_is_removed() -> None:
    tree = native_trace(documents=[("doc.a", "A."), ("doc.b", "B.")], question="Q?").tree
    everything = tree.render(frozenset(tree.all_ids())).sha256()
    fewer = tree.render(frozenset({"doc.a"})).sha256()
    assert everything != fewer
    assert len(everything) == 64


def test_token_estimate_is_the_documented_heuristic() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcde") == 2

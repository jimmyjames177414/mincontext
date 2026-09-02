# Extending MinContext

Three extension points, each a small interface. None of them requires touching the reducer.

## 1. Providers

A provider answers a rendered request. The protocol is in `src/mincontext/providers/__init__.py`:

```python
class Provider(Protocol):
    name: str

    def describe(self) -> ModelDescriptor:
        """Recorded in every trial and in the manifest."""

    def complete(self, request: RenderedRequest, *, repeat_index: int) -> ProviderResponse:
        """Answer once. repeat_index distinguishes repeats of the same prompt."""
```

Three ship: `openai_compat` (any `/v1/chat/completions` endpoint), `cassette` (offline replay),
`mock` (a plain Python function).

Two things a new provider must get right:

- **`repeat_index` matters.** It is part of the cache key whenever the run is stochastic. If your
  provider ignores it and returns a cached answer of its own, the statistics quietly collapse.
- **Never throw away tool calls.** When a model answers with tool calls and no prose, serialise
  them into `text` as `{"tool_calls": [...]}`. A predicate cannot match a response you discarded.

Before adding a provider, check whether the endpoint is OpenAI-compatible. Most are, and then it
is a `--base-url`, not code.

## 2. Predicate types

`src/mincontext/predicate.py`. Add the type name to `PREDICATE_TYPES` and write a
`_match_<name>(self, text: str) -> tuple[bool, dict[str, Any]]` method; dispatch is by name.
Return `(matched, detail)`; `detail` lands in the CXS `Outcome` and is truncated for size.

If the type executes anything, add it to `EXECUTING_TYPES` so the file-sourced-predicate guard
covers it, and teach `reproduce.py` to refuse it.

Also update:

- `schemas/cxs/failure-predicate.schema.json` - the `type` enum
- `parse_predicate_arg` - the command-line shorthand
- `src/mincontext/_reproduce_template.py` - if the type can be evaluated without executing
  anything, so packaged reproducers understand it
- `tests/test_package.py::test_the_two_predicate_implementations_agree` - a case for the new type

That last one exists because `reproduce.py` may not import this package, so it re-implements
predicate evaluation. Duplication is the price of the zero-dependency guarantee, and that test is
what stops the copies drifting.

## 3. Trace loaders

`src/mincontext/trace.py`. A loader turns a file into a `Trace`: build `ContextUnit`s with `_mk`,
which attaches paragraph and sentence children, then construct a `ContextTree`.

The interesting design decision in a loader is *what kind each part gets*, because kind decides
reduction order. Exporters from tracing tools are the obvious gap: LangSmith, Langfuse and
Phoenix all have JSON exports, and mapping them onto `document` / `tool_schema` / `tool_result` /
`memory` is the whole job. These are open `help-wanted` issues.

Register it in `load_trace`'s format sniffing, and add a round-trip test.

## Things that are not extension points

- **The reduction algorithm.** ddmin is ddmin. If you want ProbDD or a different search, that is
  a new module in `reduce/`, not a hook.
- **The render layout.** Fixed in v0.1. Making it configurable is on the "Not built yet" list.
- **The statistics.** Wilson intervals and the M×N oracle are not pluggable on purpose: the whole
  point is that a reduction reports honestly, and a pluggable oracle is a pluggable way to stop
  doing that.

## Working on the code

```bash
uv venv && uv pip install -e ".[dev]"
uv run pytest -m "not live"
uv run ruff check . && uv run ruff format --check . && uv run mypy --strict src/
```

No API key, no network, no credit card. If a change makes any of that untrue, it is the wrong
change.

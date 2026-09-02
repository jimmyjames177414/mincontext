# Contributing

Contributions are welcome. The bar is that a change keeps the project honest and keeps it
runnable by someone with no API key.

## Setup

```bash
git clone https://github.com/jimmyjames177414/mincontext
cd mincontext
uv venv && uv pip install -e ".[dev]"
```

Python 3.10 or newer. `uv` is what CI uses; `python -m venv` and `pip install -e ".[dev]"` work
just as well.

## The checks

```bash
uv run pytest -m "not live"                 # the whole suite, offline
uv run ruff check .
uv run ruff format --check .
uv run mypy --strict src/
```

All four run in CI on Python 3.10 through 3.13, plus one macOS and one Windows job, **with no
secrets configured at all**. If your change needs a key or a network call to test, mark it
`@pytest.mark.live` and it will be deselected by default - but a feature whose only test is a
live one is a feature nobody else can verify, so prefer a cassette.

## Things that are not negotiable

These are the properties that make the project worth using. A change that breaks one of them
will be asked to change, however good the rest of it is.

1. **No runtime dependencies.** `pip install mincontext` installs nothing else. If you need a
   library, check whether the standard library will do; it usually will.
2. **The emitted `reproduce.py` imports nothing outside the standard library.**
   `tests/test_package.py` runs it under `python -I -S`, which removes `site-packages` from
   `sys.path` entirely.
3. **The suite runs offline with no API key.** No exceptions outside `-m live`.
4. **No invented numbers.** Anything numeric in the README or the docs must be reproducible by a
   command in that file, or labelled synthetic. See below.
5. **The baseline gate stays a hard stop.** Never a warning, never a flag that skips it silently.
6. **Fixtures say what they are.** A synthetic cassette that does not carry a `label` fails to
   load; that is enforced in `providers/cassette.py`, not by convention.

## Evidence, proportional to the change

- Algorithm or statistics: a test that would fail without the change. The two files worth
  reading first are `tests/test_flakiness_multiplier.py`, which runs both oracle modes against
  the same seeded landscape and compares outcomes rather than asserting a claim, and
  `tests/test_oracle_cache.py`, which includes a test showing what the bug it prevents would
  look like.
- A new predicate type or provider: round-trip tests, plus the parity test in
  `tests/test_package.py` if `reproduce.py` needs to understand it too.
- Docs: check the commands you wrote actually run.

Seeded experiments are fine and are used throughout, but they must be *deterministic*: a test
that passes at seed 7 and fails at seed 8 is not evidence.

## Numbers in documentation

Every figure in `README.md` comes from the offline demo, which anyone can run:

```bash
mincontext reduce examples/poisoned_rag/trace.json \
    --predicate-file examples/poisoned_rag/predicate.json \
    --cassette examples/poisoned_rag/cassette.json
```

If your change moves those numbers, update the README with the new literal output rather than
approximating it. `tests/test_examples.py` will fail if the demo stops doing what the README
says it does.

Phrases this project does not use about itself: "first ever", "the first tool to",
"revolutionary", "state of the art" without a cited measurement, "solves hallucination".
`NOVELTY.md` has the full list of claims this project must never make, with the prior art that
makes each one false.

## Good first issues

Genuinely small, genuinely useful:

- A new predicate type.
- A trace loader for another format (Anthropic's messages shape, a Langfuse export).
- Better `mincontext show` rendering.
- A token estimator that uses a real tokenizer, behind an optional extra.

Larger, marked `help-wanted`: token-level reduction, ProbDD, tracing-tool importers,
cost-optimal trial allocation, reducing tool `parameters` property by property.

## Commits and pull requests

Small commits with messages that say *why*. Squashing is fine. Describe what you changed, what
evidence you have, and what you are unsure about - the last one is the most useful part of a
pull request and the easiest to leave out.

## Conduct

See `CODE_OF_CONDUCT.md`. Security issues go to `SECURITY.md`, not to a public issue.

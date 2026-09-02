---
name: Feature request
about: Propose something mincontext should do and does not
title: ''
labels: enhancement
assignees: ''
---

## The problem

<!-- What were you trying to do when you needed this? Concrete beats general. -->

## What you would like to happen

## Is it already on the list?

The README has a "Not built yet" section, and those items are open issues with `help-wanted`.
If yours is one of them, comment there instead so the discussion stays in one place:

- token-level reduction
- importers for LangSmith / Langfuse / Phoenix exports
- ProbDD
- multi-turn agent loop replay
- cost-optimal trial allocation
- reducing tool `parameters` property by property
- a configurable render template
- YAML predicate files

## Constraints worth knowing before you propose

These are deliberate and a proposal that breaks one will be a harder sell:

- **Zero runtime dependencies.** `pip install mincontext` installs nothing else.
- **The emitted `reproduce.py` imports only the standard library**, and CI enforces it by
  running the script under `python -I -S`.
- **The whole suite runs offline with no API key.**
- **No invented numbers anywhere in the documentation.**

If your proposal needs one of these relaxed, say so and why - it is a real conversation, not an
automatic no.

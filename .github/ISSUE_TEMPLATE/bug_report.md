---
name: Bug report
about: Something in mincontext itself behaves wrongly
title: ''
labels: bug
assignees: ''
---

## What happened

<!-- The command you ran and what it printed. Paste the real output; a paraphrase costs a
     round trip. Redact anything confidential in your prompt first: MinContext does not
     redact for you. -->

```console
$ mincontext ...
```

## What you expected instead

## A reproducer, if you have one

The best possible bug report for this project is one made with this project: run
`mincontext reduce` on a trace that triggers the problem and attach the emitted package, or the
`report.json` from the results directory. If the failure is in the reduction itself, the
`trials.jsonl` is the useful file.

If you cannot share your context, a synthetic trace that reproduces the behaviour is just as
good. `examples/poisoned_rag/build_trace.py` is a worked example of building one.

## Environment

- mincontext version: <!-- mincontext --version -->
- Python version:
- Operating system:
- Provider: <!-- openai-compat and which endpoint, cassette, or mock -->
- Flags that matter: <!-- --stats-mode, --trials, --threshold, --unit-order, --levels -->

## Anything else

<!-- Did the baseline gate pass? Were there warnings in the report? Was the run partial? -->

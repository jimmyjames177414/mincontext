# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- `--dry-run` no longer asks for `--base-url` and `--model`. It calls no model.
- `predicate.json` and `expected.json` in a reproducer package give the trials and the threshold
  of the run. They always said 10 and 0.8.
- The dry run says that its upper bound covers whole units only, not the finer levels.
- `docs/trace-format.md` names `system_removable`, the key that pins the system prompt, and
  `docs/predicates.md` says where to read the model's answers when the baseline gate stops a run.

## [0.1.0] - 2026-09-02

First release. Nothing here has been used in anger yet; treat the version number literally.

### Added

- `mincontext reduce` - minimise a failing context and emit a reproducer package.
- `mincontext verify` - re-run a package and report its reproduction rate.
- `mincontext show` - print the context unit tree with ids and token estimates.
- **Heterogeneous typed context units.** `system`, `message`, `document`, `tool_schema`,
  `tool_result` and `memory` are separate removable kinds with their own rendering rules and a
  reduction order between them, rather than one text blob. Tool schemas and tool results are
  first-class reduction targets: a failure can be narrowed to one sentence of one tool
  description.
- **Hierarchical descent**, HDD-style: whole units, then paragraphs, then sentences.
  Decomposition is lossless, so removing nothing renders byte-identical output.
- **M×N dynamic sampling oracle** (Groce & Holmes, QRS 2020) as the default, in place of the
  K-of-N threshold that a naive implementation would use. `--stats-mode kofn` keeps the
  single-round behaviour available for comparison.
- **Baseline gate.** The failure must reproduce on the full context before anything is reduced;
  otherwise the run aborts with the observed rate and exit code 2.
- **Fresh-sample verification.** The winning subset is re-checked at a repeat offset the search
  never used, so it is not re-scored on the samples that made it win.
- **Reproducer packages** whose `reproduce.py` runs on the Python standard library alone, with
  an offline cassette mode. It refuses to execute `script` predicates it was handed.
- **CXS v0.1 output**: `manifest.json`, `interventions.json`, append-only `trials.jsonl` and
  `outcomes.jsonl`, `report.json` and `report.md`, validated against vendored schemas.
- Providers for any OpenAI-compatible endpoint, for cassettes (recorded or labelled synthetic),
  and a mock. Zero runtime dependencies.
- Content-addressed SQLite response cache. The key includes `repeat_index` whenever the run is
  stochastic, because reusing one sample across repeats destroys the statistics.
- `--dry-run`, `--max-calls`, `--cache-dir`, `--no-cache`, `--json` on every command.
- Wilson score intervals on every reported rate. No bare percentages.
- `examples/poisoned_rag/` - a 31-document synthetic RAG failure that reduces offline, with a
  labelled synthetic cassette and the generator that built it.

### Known limitations

See the "Honest limitations" and "Not built yet" sections of `README.md`. In particular: no
token-level reduction, no tracing-tool importers, text only, and every number in the
documentation comes from the synthetic demo rather than from a benchmark.

[Unreleased]: https://github.com/jimmyjames177414/mincontext/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/jimmyjames177414/mincontext/releases/tag/v0.1.0

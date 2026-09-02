# NOVELTY.md — MinContext

Novelty gate completed 2026-09-02, before any code was written. Every claim below is sourced.
Where prior art beat us to something, this document says so plainly.

---

## 1. Problem

A failing LLM or agent interaction arrives as an 80k-token blob: system prompt, conversation
history, retrieved documents, tool schemas, tool results, memory. Nobody can act on that. In
every other area of software engineering we shrink a failure to a minimal reproducer before we
debug it or file it. There is no accepted way to do that for AI context.

## 2. Existing closest projects

### Peer-reviewed, and directly on target
- **Zhu, Mansur, Schäf, Chen, Lepoint, Visser — "Delta Debugging for LLM-integrated Systems",
  ICSE 2026 (SEIP).** doi:[10.1145/3786583.3786854](https://doi.org/10.1145/3786583.3786854) ·
  [Amazon Science](https://www.amazon.science/publications/delta-debugging-for-llm-integrated-systems).
  UC Davis + AWS. Adapts **ND3MIN** to LLMs: *"For each subset test, we perform N repeated
  trials and require more than K failures out of N runs to classify a subset as
  failure-inducing."* Reduced 502 segments to 3 in a real-world example. **This is the research
  version of MinContext's core.** No tool or artifact is released.
- **ND3MIN originates in** Clapp, Bastani, Anand, Aiken, *Minimizing GUI Event Traces*, FSE 2016
  — [PDF](http://web.stanford.edu/~lazaro/lazaro-fse2016-final.pdf). The ICSE paper adapted it.
- **DDOR: Delta Debugging for Explainable Overrefusal Testing and Repair** —
  [arXiv:2606.03601](https://arxiv.org/abs/2606.03601). ddmin over prompts for minimal
  refusal-triggering fragments; sidesteps nondeterminism using a near-deterministic guard model.
- **Groce & Holmes, QRS 2020** — [PDF](https://agroce.github.io/qrs20-2.pdf). Shows that naive
  threshold-based reduction is unsound (see §7).
- **Zeller & Hildebrandt** — the original ddmin.

### Shipped software
- **`promptmin`** ([npm](https://www.npmjs.com/package/promptmin) ·
  [PyPI](https://pypi.org/project/promptmin/)) — MIT, published 2026-01-16, ~32 downloads/month.
  Has `--strategy ddmin`, `--granularity sections|blocks|sentences|lines`, `--stability-mode
  strict|kofn`. **Its linked source repo `github.com/10fra/promptmin` returns 404.**
- **`rishika1099/LLM-Failure-Minimizer`** — MIT, 0 stars, last push 2026-08-16. Real ddmin over
  role-tagged prompt segments with a majority-vote oracle.

### Adjacent, and frequently confused with this
- **ContextCite** ([arXiv:2409.00729](https://arxiv.org/abs/2409.00729), NeurIPS 2024) —
  ablation-based *attribution*, ranks which sources caused a statement. Does not search for a
  minimal failing subset.
- **AgentDebugX** ([arXiv:2607.18754](https://arxiv.org/html/2607.18754)) — detect → attribute →
  recover → rerun, and notably ships an "Error Hub" for sharing scrubbed failure bundles. No
  minimisation.
- **TrajDebug** ([arXiv:2608.06346](https://arxiv.org/abs/2608.06346)) — localises the earliest
  critical error step. Localisation, not reduction.
- **Observability** — LangSmith, Langfuse, Arize Phoenix, W&B Weave. These **record and replay**
  a failure. None **shrinks** one.
- **Prompt compression** — LLMLingua and relatives optimise a *working* prompt for cost.
  Different problem, opposite direction.

## 3. Exact overlap

- The **algorithm** (ddmin, and ND3MIN for nondeterminism) is published prior art. We did not
  invent it.
- The **K-of-N statistical threshold** is published *and* already shipped (`promptmin
  --stability-mode kofn`).
- **ddmin applied to LLM prompts** exists in peer-reviewed work and in two shipped packages.

**The category is claimed.** MinContext is not first.

## 4. Exact differentiation

Five capabilities, each verified absent from every source in §2:

1. **Heterogeneous, separately-typed context units.** Every shipped reducer treats the input as
   one text blob with textual granularities. The ICSE method reduces only "reference segments"
   the model cited in its chain-of-thought. Nothing treats **messages, retrieved documents, tool
   schemas, tool results and memory entries** as first-class removable types with a reduction
   order between them.
2. **Tool schemas and tool results as reduction targets.** Zero hits across every search angle,
   despite agent failures very often tracing to one bad tool description or one malformed result.
3. **A portable reproduction package.** Nothing found packages {minimal context + runner config
   + oracle definition + trial parameters} such that a third party can re-run and see the
   failure. Our `reproduce.py` runs on the Python standard library alone.
4. **Correct statistics.** We implement Groce & Holmes M×N dynamic sampling, not plain K-of-N.
   See §7 — this fixes a real, published unsoundness.
5. **No instrumentation required.** The ICSE method needs semantic markers injected into the
   input and depends on chain-of-thought faithfulness (a limitation the paper itself
   acknowledges, citing Turpin et al.). DDOR needs a task-specific guard model. MinContext works
   on an opaque request/response pair with a user-supplied oracle.

Plus the unglamorous one: the two shipped competitors are a 0-star personal repo and a package
whose source 404s. **The category is claimed; a credible maintained implementation is not.**

## 5. Why someone would use this instead

- You have a failing agent and a 60k-token context, and you want a 1k-token bug report.
- You want to hand a colleague something they can *run*, not a screenshot.
- You want the reduction to be statistically honest rather than a lucky sample.
- You do not want to instrument your prompts or adopt a framework.

## 6. Research questions this makes askable

1. Which context unit type carries failures most often — documents, tool schemas, or tool results?
2. How much of a typical agent failure's context is irrelevant? (Expect a large, quotable number.)
3. Does minimal-context size correlate with how fixable a bug is?
4. Do minimised reproducers transfer across models — is a context that breaks model A minimal
   for model B?
5. How much does the flakiness-multiplier effect distort naive reducers in practice?

## 7. Claims we MUST NOT make

| Forbidden claim | Why it is false | Source |
|---|---|---|
| "First to apply delta debugging to LLM context" | ICSE 2026 (Amazon/UC Davis), DDOR | doi:10.1145/3786583.3786854 |
| "We invented statistical/nondeterministic delta debugging" | ND3MIN, FSE 2016 | Clapp et al. |
| "The first prompt minimizer" | `promptmin` shipped 2026-01-16 | npm/PyPI |
| "No open-source tool does this" | `LLM-Failure-Minimizer` exists | github.com/rishika1099/LLM-Failure-Minimizer |
| "Delta debugging with a K-of-N threshold is sound" | Groce & Holmes: *"delta-debugging can easily act as a flakiness multiplier"* | agroce.github.io/qrs20-2.pdf |
| "Same thing as prompt compression" (or letting readers assume it) | Different objective entirely | — |

Also banned: "first ever", "revolutionary", "solves AI debugging".

## 8. Recommendation

**GO, with mandatory reframing.**

The algorithm is prior art and the README must say so in the first screenful. The contribution
is the open, correct, agent-shaped implementation plus the reproducer package format. That is a
legitimate and defensible open-source contribution — *"we shipped the tool the paper described,
and fixed a known statistical flaw while doing it"* is a stronger and more credible pitch than
a false novelty claim, particularly to the research-adjacent audience this project targets.

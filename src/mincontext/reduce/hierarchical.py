"""Level-by-level descent down the context unit tree, HDD style.

Reduce the coarse typed units to 1-minimality, then expand the survivors into paragraphs and
reduce those, then into sentences. Coarse-first matters for cost: throwing every sentence in
an 80k-token context into one ddmin pass would be quadratic in the number of sentences, when
almost all of them belong to documents that a single coarse pass deletes wholesale.

Reduction order between unit types
----------------------------------
Within a level, ``--unit-order staged`` (the default) reduces one *kind group* at a time, in
the order retrieved content, conversation history, tool results, tool schemas, system prompt.
Retrieved content first because it is usually the bulk and usually the least load-bearing;
the system prompt last because it usually is. Each group's ddmin runs with the other groups
held fixed.

That is a deliberate trade. Staging is cheaper and the reduction path is much easier to read,
but the result is only 1-minimal *within each group*: a document that could have been dropped
once a tool schema went first will survive. ``--unit-order flat`` puts every unit in a single
pass and gives up the cheapness for a stronger minimality property. Neither is globally
minimal, because ddmin is not.

The baseline gate
-----------------
Before any of this, the failure must reproduce on the full context. Reducing a failure that
does not reproduce is the single most common way this tool could hand back a confident,
meaningless answer, so it aborts rather than warns.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

from ..errors import BaselineNotReproducedError, BudgetExhausted
from ..oracle import Oracle, OracleResult, Verdict
from ..units import LEVEL_NAMES, STAGE_ORDER, ContextTree, ContextUnit
from .nd3min import nd3min

Progress = Callable[[str], None]


@dataclass
class ReductionStep:
    """One kind group at one level, and what it cost."""

    level: int
    level_name: str
    stage: str
    candidates: int
    survivors: int
    removed: list[str] = field(default_factory=list)
    evaluations: int = 0
    model_calls: int = 0
    budget_exhausted: bool = False


@dataclass
class ReductionResult:
    kept: frozenset[str]
    baseline: OracleResult
    final: OracleResult
    steps: list[ReductionStep] = field(default_factory=list)
    partial: bool = False
    levels_run: int = 0

    @property
    def removed_ids(self) -> list[str]:
        removed: list[str] = []
        for step in self.steps:
            removed.extend(step.removed)
        return removed


def _subtree_ids(unit: ContextUnit) -> frozenset[str]:
    return frozenset(node.id for node in unit.walk())


def _reachable(unit: ContextUnit, tree: ContextTree, kept: frozenset[str]) -> bool:
    """True when the unit and every ancestor of it are still present."""
    node: ContextUnit | None = unit
    while node is not None:
        if node.id not in kept:
            return False
        node = tree[node.parent] if node.parent else None
    return True


def _stage_groups(
    candidates: Sequence[ContextUnit], unit_order: str
) -> list[tuple[str, list[ContextUnit]]]:
    if unit_order == "flat":
        return [("all", list(candidates))] if candidates else []
    if unit_order != "staged":
        raise ValueError("unit_order must be 'staged' or 'flat'")

    remaining = list(candidates)
    groups: list[tuple[str, list[ContextUnit]]] = []
    for kinds in STAGE_ORDER:
        wanted = set(kinds)
        members = [u for u in remaining if u.root_kind in wanted]
        if members:
            groups.append(("+".join(kinds), members))
            remaining = [u for u in remaining if u.root_kind not in wanted]
    if remaining:
        groups.append(("other", remaining))
    return groups


def reduce_context(
    tree: ContextTree,
    oracle: Oracle,
    *,
    unit_order: str = "staged",
    max_level: int = 2,
    progress: Progress | None = None,
) -> ReductionResult:
    """Reduce ``tree`` to a 1-minimal context that still reproduces the failure.

    Raises :class:`~mincontext.errors.BaselineNotReproducedError` if the failure does not
    reproduce on the full context.
    """

    def say(message: str) -> None:
        if progress is not None:
            progress(message)

    tree.expand_to(0)
    kept = frozenset(tree.all_ids())

    say("baseline: checking the failure reproduces on the full context")
    baseline = oracle.evaluate(kept, complete=True)
    if not baseline.reproduced:
        raise BaselineNotReproducedError(
            "the failure does not reproduce on the FULL context "
            f"({baseline.describe()}, needed {oracle.k}/{oracle.n} in each of "
            f"{oracle.m} round(s)).\n"
            "Nothing was reduced, because reducing a failure that does not reproduce would "
            "produce a confident-looking answer about nothing. Check the predicate matches "
            "what the model actually returns, or raise --trials if the failure is rare."
        )
    say(f"baseline: reproduced {baseline.describe()}")

    steps: list[ReductionStep] = []
    partial = False
    levels_run = 0
    depth_limit = min(max_level, tree.max_depth())

    for depth in range(depth_limit + 1):
        tree.expand_to(depth)
        candidates = [
            unit
            for unit in tree.units_at_depth(depth)
            if unit.removable and _reachable(unit, tree, kept)
        ]
        if not candidates:
            continue
        levels_run = depth + 1
        level_name = _level_name(depth)

        for stage_name, members in _stage_groups(candidates, unit_order):
            before_evaluations = oracle.evaluations
            before_calls = oracle.budget.used
            fixed = kept - _union(_subtree_ids(u) for u in members)

            # ddmin never proposes the empty subset: its loop stops at one element, so a
            # group is always left with at least one survivor. That is right for classical
            # delta debugging, where the empty input does not fail by construction. Here a
            # whole kind group being irrelevant is the common case -- an agent failure
            # usually needs none of the conversation history -- so the empty subset is
            # tested once, up front, for the price of a single verdict.
            try:
                if oracle.test(fixed):
                    survivors: list[ContextUnit] = []
                    exhausted = False
                else:
                    run = nd3min(members, _stage_test(oracle, fixed))
                    survivors = list(run.result)
                    exhausted = run.budget_exhausted
            except BudgetExhausted:
                survivors = list(members)
                exhausted = True

            kept = fixed | _union(_subtree_ids(u) for u in survivors)
            survivor_ids = {u.id for u in survivors}
            removed = [u.id for u in members if u.id not in survivor_ids]

            steps.append(
                ReductionStep(
                    level=depth,
                    level_name=level_name,
                    stage=stage_name,
                    candidates=len(members),
                    survivors=len(survivors),
                    removed=removed,
                    evaluations=oracle.evaluations - before_evaluations,
                    model_calls=oracle.budget.used - before_calls,
                    budget_exhausted=exhausted,
                )
            )
            say(
                f"level {depth} ({level_name}) / {stage_name}: "
                f"{len(members)} -> {len(survivors)} units"
                + (" [budget exhausted]" if exhausted else "")
            )
            if exhausted:
                partial = True
                break
        if partial:
            break

    say("verifying the reduced context on fresh samples")
    try:
        final = oracle.evaluate(kept, complete=True, repeat_offset=oracle.verification_offset)
    except BudgetExhausted:
        partial = True
        final = OracleResult(
            verdict=Verdict.NOT_REPRODUCED,
            intervention_id="unverified",
            failures=0,
            trials=0,
            rounds_run=0,
        )
        say("verification did not run: --max-calls was reached first")

    return ReductionResult(
        kept=kept,
        baseline=baseline,
        final=final,
        steps=steps,
        partial=partial,
        levels_run=levels_run,
    )


def _stage_test(oracle: Oracle, fixed: frozenset[str]) -> Callable[[tuple[ContextUnit, ...]], bool]:
    """The boolean ddmin sees: keep this subset of one kind group, hold everything else."""

    def test(subset: tuple[ContextUnit, ...]) -> bool:
        return oracle.test(fixed | _union(_subtree_ids(u) for u in subset))

    return test


def _level_name(depth: int) -> str:
    return LEVEL_NAMES[depth] if depth < len(LEVEL_NAMES) else f"depth{depth}"


def _union(sets: Iterable[frozenset[str]]) -> frozenset[str]:
    out: set[str] = set()
    for item in sets:
        out |= item
    return frozenset(out)

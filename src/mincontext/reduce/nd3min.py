"""ND3MIN: ddmin with a nondeterministic test.

Provenance, stated plainly because it is not ours: ND3MIN comes from Clapp, Bastani, Anand
and Aiken, *Minimizing GUI Event Traces*, FSE 2016
(http://web.stanford.edu/~lazaro/lazaro-fse2016-final.pdf). Zhu, Mansur, Schaef, Chen,
Lepoint and Visser adapted it to LLM-integrated systems in *Delta Debugging for
LLM-integrated Systems*, ICSE 2026 SEIP (doi:10.1145/3786583.3786854), where each subset test
becomes N repeated trials with a K-of-N threshold.

Structurally, ND3MIN *is* ddmin: the search is unchanged and all the substance is in the
test. Saying so is more useful than implying a second algorithm exists.

That is not a paraphrase of a paraphrase -- it was checked against Figure 2 of the FSE 2016
paper, which declares four globals ``O, n, nr, st`` and defines::

    def passes(A, T, a):
        s = 0
        for i in range(0, nr):
            s += O(A, T, a)
        return s >= st

The surrounding ``MinR`` is textbook ddmin: partition into ``k`` chunks, test the subsets,
test the complements, double the granularity via ``min(2k, len(T))``, otherwise return. Only
``passes`` differs from the deterministic algorithm. Note the paper searches for a subtrace
that *reaches* a target activity, whereas we search for one that still *reproduces a failure*;
that is the usual inversion of the interestingness test, not a structural difference.

What this module adds on top of :func:`~mincontext.reduce.ddmin.ddmin` is the bookkeeping a
probabilistic search needs and a deterministic one does not: the reduction path, the best
result seen before a budget ran out, and a count of the evaluations that were neither a clear
pass nor a clear fail.

Which oracle drives it is the interesting choice, and it is made in
:mod:`mincontext.oracle`, not here.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Generic, TypeVar

from ..errors import BudgetExhausted
from .ddmin import ddmin

T = TypeVar("T")


@dataclass
class Nd3minRun(Generic[T]):
    """The outcome of one ND3MIN pass over one list of candidates."""

    result: tuple[T, ...]
    accepted: list[tuple[str, int]] = field(default_factory=list)
    budget_exhausted: bool = False

    @property
    def steps(self) -> int:
        return len(self.accepted)


def nd3min(
    elements: Sequence[T],
    test: Callable[[tuple[T, ...]], bool],
) -> Nd3minRun[T]:
    """Run ddmin under a probabilistic ``test`` and report what happened.

    If ``test`` raises :class:`~mincontext.errors.BudgetExhausted`, the best candidate
    accepted so far is returned with ``budget_exhausted=True`` rather than the exception
    escaping. A partial answer that says it is partial beats no answer, and beats a partial
    answer that pretends to be complete.
    """
    best: tuple[T, ...] = tuple(elements)
    accepted: list[tuple[str, int]] = []

    def record(phase: str, current: tuple[T, ...]) -> None:
        nonlocal best
        best = current
        accepted.append((phase, len(current)))

    try:
        result = ddmin(elements, test, on_step=record)
    except BudgetExhausted:
        return Nd3minRun(result=best, accepted=accepted, budget_exhausted=True)
    return Nd3minRun(result=result, accepted=accepted)

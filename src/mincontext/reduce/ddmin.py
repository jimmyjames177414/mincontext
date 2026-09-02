"""Classical minimising delta debugging (ddmin).

Zeller & Hildebrandt, *Simplifying and Isolating Failure-Inducing Input*, IEEE TSE 2002.
This is their algorithm, not a variant of it: subsets first, then complements, then finer
granularity, until the result is 1-minimal.

1-minimal means "removing any single remaining element makes the failure go away". It does
not mean globally minimal, and no amount of running it longer will make it so. That is a
property of the algorithm, stated in the README's limitations rather than glossed over.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

T = TypeVar("T")

Test = Callable[[tuple[T, ...]], bool]
OnStep = Callable[[str, tuple[T, ...]], None]


def split_into(elements: Sequence[T], n: int) -> list[tuple[T, ...]]:
    """Split into ``n`` chunks of as near equal size as possible, in order, no empties."""
    if n <= 1:
        return [tuple(elements)]
    total = len(elements)
    chunks: list[tuple[T, ...]] = []
    start = 0
    for i in range(n):
        end = ((i + 1) * total) // n
        if end > start:
            chunks.append(tuple(elements[start:end]))
        start = end
    return chunks


def ddmin(
    elements: Sequence[T],
    test: Test[T],
    *,
    on_step: OnStep[T] | None = None,
) -> tuple[T, ...]:
    """Reduce ``elements`` to a 1-minimal subsequence that still satisfies ``test``.

    ``test`` must already be true for the whole of ``elements``; checking that is the
    caller's job, and in this project it is the baseline gate's job. Passing an input that
    does not fail produces a meaningless answer, which is exactly why the gate exists.

    ``on_step`` is called with ``("subset" | "complement", new_elements)`` every time a
    smaller candidate is accepted, so a caller can record the reduction path or keep hold of
    the best result found before a budget ran out.
    """
    current = tuple(elements)
    granularity = 2

    while len(current) >= 2:
        # Chunks are index ranges, not value slices, so a sequence with duplicate elements
        # (a string reduced character by character, say) drops the right occurrence.
        chunks = split_into(range(len(current)), granularity)

        # Phase 1: can one chunk alone still fail?
        for chunk in chunks:
            candidate = tuple(current[i] for i in chunk)
            if test(candidate):
                current = candidate
                granularity = 2
                if on_step is not None:
                    on_step("subset", current)
                break
        else:
            # Phase 2: can we drop one chunk and still fail?
            reduced = False
            for chunk in chunks:
                dropped = set(chunk)
                complement = tuple(e for i, e in enumerate(current) if i not in dropped)
                if complement and test(complement):
                    current = complement
                    granularity = max(granularity - 1, 2)
                    reduced = True
                    if on_step is not None:
                        on_step("complement", current)
                    break
            if not reduced:
                # Phase 3: finer granularity, or stop if we are already at singletons.
                if granularity >= len(current):
                    break
                granularity = min(granularity * 2, len(current))

    return current

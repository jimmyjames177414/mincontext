"""Reduction algorithms.

``ddmin`` is Zeller & Hildebrandt's minimising delta debugging, unchanged, with a
deterministic test. ``nd3min`` is the same search driven by a repeated-trial oracle, which is
what ND3MIN means (Clapp et al., FSE 2016; adapted to LLMs by Zhu et al., ICSE 2026).
``hierarchical`` drives them level by level down the context unit tree.

None of these modules import a provider, a cache or an HTTP client. They talk to a callable
that returns a boolean, which is why the whole reduction algorithm is testable offline.
"""

from __future__ import annotations

from .ddmin import ddmin, split_into
from .hierarchical import ReductionResult, ReductionStep, reduce_context
from .nd3min import nd3min

__all__ = [
    "ReductionResult",
    "ReductionStep",
    "ddmin",
    "nd3min",
    "reduce_context",
    "split_into",
]

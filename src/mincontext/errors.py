"""Exception types. All inherit from :class:`MinContextError` so a caller can catch one thing."""

from __future__ import annotations


class MinContextError(Exception):
    """Base class for every error this package raises deliberately."""


class TraceLoadError(MinContextError):
    """The input trace could not be read, parsed, or understood."""


class PredicateError(MinContextError):
    """A failure predicate was malformed, or failed while being evaluated."""


class ProviderError(MinContextError):
    """A model provider could not answer."""


class BaselineNotReproducedError(MinContextError):
    """The failure does not reproduce on the FULL context.

    Reducing a failure that does not reproduce is the single most common way this tool
    could lie to a user, so it is a hard stop rather than a warning.
    """


class BudgetExhausted(MinContextError):
    """``--max-calls`` was reached.

    The reducer catches this and emits its best result so far, labelled ``partial``.
    It is never swallowed silently.
    """

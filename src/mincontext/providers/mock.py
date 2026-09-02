"""A deterministic in-process provider, for tests and for ``--dry-run`` style exploration."""

from __future__ import annotations

import hashlib
from collections.abc import Callable

from ..cxs import ModelDescriptor
from ..units import RenderedRequest
from . import ProviderResponse, flatten_prompt

Responder = Callable[[str, int], str]


def _echo_digest(prompt: str, repeat_index: int) -> str:
    """The default responder: stable, prompt-dependent, and obviously not a real answer."""
    digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12]
    return f"mock-response {digest} repeat={repeat_index}"


class MockProvider:
    """Answers from a plain Python function of ``(flattened prompt, repeat index)``.

    Deterministic by construction, so a test that uses it is reproducible. Counts its calls
    so tests can assert on cache behaviour.
    """

    def __init__(
        self,
        responder: Responder | None = None,
        *,
        model: str = "mock",
        params: dict[str, object] | None = None,
    ) -> None:
        self.name = "mock"
        self._responder: Responder = responder or _echo_digest
        self._model = model
        self._params = dict(params or {"temperature": 0.0})
        self.calls = 0
        self.seen: list[tuple[str, int]] = []

    def describe(self) -> ModelDescriptor:
        return ModelDescriptor(
            provider="mock", model=self._model, params=dict(self._params), base_url=None
        )

    def complete(self, request: RenderedRequest, *, repeat_index: int) -> ProviderResponse:
        prompt = flatten_prompt(request)
        self.calls += 1
        self.seen.append((request.sha256(), repeat_index))
        return ProviderResponse(
            text=self._responder(prompt, repeat_index),
            usage={"prompt_tokens": request.token_estimate, "completion_tokens": None},
            latency_ms=0,
        )

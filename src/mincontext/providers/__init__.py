"""Model providers.

One adapter targets any OpenAI-compatible ``/v1/chat/completions`` endpoint, which covers
Ollama, vLLM, LM Studio, llama.cpp's server, OpenRouter, Together, Groq, DeepSeek and OpenAI
itself. Choosing a provider is a URL and an env var, never a code change.

The other two adapters take no network at all: :class:`~mincontext.providers.mock.MockProvider`
for tests, and :class:`~mincontext.providers.cassette.CassetteProvider` for replaying recorded
responses or running a labelled synthetic model. The whole test suite and the whole demo run
with no API key configured.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from ..cxs import ModelDescriptor
from ..units import RenderedRequest


@dataclass
class ProviderResponse:
    """One model answer, normalised.

    ``text`` is what predicates see. When a model answers with tool calls and no prose,
    adapters serialise the tool calls into ``text`` as
    ``{"tool_calls": [...]}`` so that ``contains:delete_user`` and
    ``json_path:tool_calls[0].function.name==delete_user`` both work on the same response.
    """

    text: str
    usage: dict[str, Any] | None = None
    latency_ms: int | None = None
    raw: dict[str, Any] | None = field(default=None, repr=False)


class Provider(Protocol):
    """The extension point. See ``docs/extending.md``."""

    name: str

    def describe(self) -> ModelDescriptor:
        """Return the ModelDescriptor recorded in every trial and in the manifest."""
        ...

    def complete(self, request: RenderedRequest, *, repeat_index: int) -> ProviderResponse:
        """Answer one request. ``repeat_index`` distinguishes repeats of the same prompt."""
        ...


def flatten_prompt(request: RenderedRequest) -> str:
    """The whole request as one string, for substring and regex matching by offline providers."""
    parts = [str(m.get("content", "")) for m in request.messages]
    if request.tools:
        for tool in request.tools:
            function = tool.get("function", {})
            parts.append(str(function.get("name", "")))
            parts.append(str(function.get("description", "")))
    return "\n".join(parts)


__all__ = [
    "Provider",
    "ProviderResponse",
    "flatten_prompt",
]

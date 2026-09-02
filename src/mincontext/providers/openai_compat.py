"""One adapter for every OpenAI-compatible ``/v1/chat/completions`` endpoint.

Uses ``urllib`` from the standard library rather than ``requests`` so that installing
MinContext pulls in nothing at all.

The API key is read from an environment variable and is never written to a manifest, a trial
record, a reproducer package or an error message.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any

from ..cxs import ModelDescriptor
from ..errors import ProviderError
from ..units import RenderedRequest
from . import ProviderResponse

DEFAULT_API_KEY_ENV = "OPENAI_API_KEY"
RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


class OpenAICompatProvider:
    """POSTs a chat-completions request and normalises the answer.

    When the model replies with tool calls and no prose, ``text`` becomes
    ``{"tool_calls": [...]}`` as JSON. Tool-selection bugs are the case this project cares
    most about, and a predicate cannot match on a response that was thrown away.
    """

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key_env: str = DEFAULT_API_KEY_ENV,
        params: dict[str, Any] | None = None,
        timeout: float = 120.0,
        max_retries: int = 3,
        backoff_seconds: float = 1.0,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.name = "openai-compatible"
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.params = dict(params or {})
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds
        self._api_key = os.environ.get(api_key_env, "")
        self._api_key_env = api_key_env
        self._extra_headers = dict(extra_headers or {})
        self.calls = 0

    @property
    def url(self) -> str:
        return f"{self.base_url}/chat/completions"

    def describe(self) -> ModelDescriptor:
        return ModelDescriptor(
            provider="openai-compatible",
            model=self.model,
            params=dict(self.params),
            base_url=self.base_url,
        )

    def complete(self, request: RenderedRequest, *, repeat_index: int) -> ProviderResponse:
        payload: dict[str, Any] = {"model": self.model, "messages": request.messages}
        if request.tools:
            payload["tools"] = request.tools
        for key in ("temperature", "top_p", "max_tokens", "seed"):
            if self.params.get(key) is not None:
                payload[key] = self.params[key]

        body = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json", **self._extra_headers}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        started = time.monotonic()
        data = self._post(body, headers)
        latency_ms = int((time.monotonic() - started) * 1000)
        self.calls += 1
        return ProviderResponse(
            text=_extract_text(data),
            usage=_extract_usage(data),
            latency_ms=latency_ms,
            raw=data,
        )

    def _post(self, body: bytes, headers: dict[str, str]) -> dict[str, Any]:
        last_error = ""
        for attempt in range(self.max_retries + 1):
            request = urllib.request.Request(self.url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    raw = response.read().decode("utf-8")
                parsed: Any = json.loads(raw)
                if not isinstance(parsed, dict):
                    raise ProviderError(f"{self.url} returned JSON that is not an object")
                return parsed
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace")[:500]
                last_error = f"HTTP {exc.code}: {detail}"
                if exc.code not in RETRYABLE_STATUS:
                    raise ProviderError(f"{self.url} returned {last_error}") from exc
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                last_error = str(exc)
            if attempt < self.max_retries and self.backoff_seconds > 0:
                time.sleep(min(self.backoff_seconds * 2.0**attempt, 8.0))
        hint = ""
        if not self._api_key:
            hint = f" (no API key found in ${self._api_key_env}; that is fine for a local server)"
        raise ProviderError(
            f"{self.url} failed after {self.max_retries + 1} attempts: {last_error}{hint}"
        )


def _extract_text(data: dict[str, Any]) -> str:
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ProviderError(f"response has no choices: {json.dumps(data)[:300]}")
    message = choices[0].get("message") or {}
    content = message.get("content")
    if isinstance(content, str) and content.strip():
        return content
    tool_calls = message.get("tool_calls")
    if tool_calls:
        return json.dumps({"tool_calls": tool_calls}, sort_keys=True)
    return content if isinstance(content, str) else ""


def _extract_usage(data: dict[str, Any]) -> dict[str, Any] | None:
    usage = data.get("usage")
    if not isinstance(usage, dict):
        return None
    return {
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
    }

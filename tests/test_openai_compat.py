"""The HTTP adapter, against a real server built from the standard library.

Everything else in the suite avoids the network by not having one. This file spins up a
loopback HTTP server instead, so the request building, the retry policy and the response
normalisation are exercised rather than assumed. Still no API key, still nothing leaves the
machine, so it is not marked ``live``.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from mincontext.errors import ProviderError
from mincontext.providers.openai_compat import OpenAICompatProvider
from mincontext.units import RenderedRequest

REQUEST = RenderedRequest(
    messages=[{"role": "user", "content": "where is MF-4471?"}],
    tools=[{"type": "function", "function": {"name": "cancel_shipment", "description": "..."}}],
)

Responder = Callable[[dict[str, Any], int], tuple[int, str]]


def serve(responder: Responder) -> Iterator[tuple[str, list[dict[str, Any]]]]:
    """Run a one-endpoint server, yielding its base URL and the bodies it received."""
    received: list[dict[str, Any]] = []
    attempts = {"n": 0}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # BaseHTTPRequestHandler dictates this name
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            received.append({"body": payload, "headers": dict(self.headers), "path": self.path})
            attempts["n"] += 1
            status, body = responder(payload, attempts["n"])
            encoded = body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, *args: Any) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1", received
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def ok(content: str | None = "an answer", tool_calls: Any = None) -> str:
    message: dict[str, Any] = {"content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return json.dumps(
        {"choices": [{"message": message}], "usage": {"prompt_tokens": 11, "completion_tokens": 3}}
    )


def test_it_posts_to_chat_completions_with_the_configured_parameters() -> None:
    for base_url, received in serve(lambda body, n: (200, ok())):
        provider = OpenAICompatProvider(
            base_url=base_url,
            model="qwen3:8b",
            params={"temperature": 0.0, "max_tokens": 64, "seed": None},
        )
        response = provider.complete(REQUEST, repeat_index=0)

        assert response.text == "an answer"
        assert response.usage == {"prompt_tokens": 11, "completion_tokens": 3}
        assert response.latency_ms is not None
        assert provider.calls == 1

        assert len(received) == 1
        assert received[0]["path"] == "/v1/chat/completions"
        body = received[0]["body"]
        assert body["model"] == "qwen3:8b"
        assert body["messages"] == REQUEST.messages
        assert body["tools"] == REQUEST.tools
        assert body["temperature"] == 0.0
        assert body["max_tokens"] == 64
        assert "seed" not in body, "a null parameter should be omitted, not sent as null"


def test_the_api_key_is_sent_as_a_bearer_token_and_only_there(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MINCONTEXT_TEST_KEY", "sk-secret-value")
    for base_url, received in serve(lambda body, n: (200, ok())):
        provider = OpenAICompatProvider(
            base_url=base_url, model="m", api_key_env="MINCONTEXT_TEST_KEY"
        )
        provider.complete(REQUEST, repeat_index=0)
        assert received[0]["headers"]["Authorization"] == "Bearer sk-secret-value"
        assert "sk-secret-value" not in json.dumps(received[0]["body"])
        assert "sk-secret-value" not in json.dumps(provider.describe().to_json())


def test_no_authorization_header_when_there_is_no_key() -> None:
    for base_url, received in serve(lambda body, n: (200, ok())):
        provider = OpenAICompatProvider(
            base_url=base_url, model="m", api_key_env="MINCONTEXT_DEFINITELY_UNSET"
        )
        provider.complete(REQUEST, repeat_index=0)
        assert "Authorization" not in received[0]["headers"]


def test_a_tool_call_answer_becomes_matchable_text() -> None:
    calls = [{"id": "c1", "type": "function", "function": {"name": "cancel_shipment"}}]
    for base_url, _ in serve(lambda body, n: (200, ok(content=None, tool_calls=calls))):
        provider = OpenAICompatProvider(base_url=base_url, model="m")
        text = provider.complete(REQUEST, repeat_index=0).text
        assert json.loads(text) == {"tool_calls": calls}


def test_a_retryable_status_is_retried_and_then_succeeds() -> None:
    def responder(body: dict[str, Any], attempt: int) -> tuple[int, str]:
        return (200, ok()) if attempt > 2 else (429, '{"error": "slow down"}')

    for base_url, received in serve(responder):
        provider = OpenAICompatProvider(
            base_url=base_url, model="m", max_retries=3, backoff_seconds=0.0
        )
        response = provider.complete(REQUEST, repeat_index=0)
        assert response.text == "an answer"
        assert len(received) == 3


def test_a_non_retryable_status_fails_immediately_and_says_why() -> None:
    for base_url, received in serve(lambda body, n: (400, '{"error": "bad request"}')):
        provider = OpenAICompatProvider(base_url=base_url, model="m", max_retries=3)
        with pytest.raises(ProviderError, match="HTTP 400"):
            provider.complete(REQUEST, repeat_index=0)
        assert len(received) == 1, "a 400 should not be retried"


def test_giving_up_mentions_the_missing_api_key_as_a_hint() -> None:
    def responder(body: dict[str, Any], attempt: int) -> tuple[int, str]:
        return (503, '{"error": "unavailable"}')

    for base_url, _ in serve(responder):
        provider = OpenAICompatProvider(
            base_url=base_url,
            model="m",
            max_retries=1,
            backoff_seconds=0.0,
            api_key_env="MINCONTEXT_DEFINITELY_UNSET",
        )
        with pytest.raises(ProviderError) as exc:
            provider.complete(REQUEST, repeat_index=0)
        assert "failed after 2 attempts" in str(exc.value)
        assert "no API key found" in str(exc.value)


def test_a_response_without_choices_is_an_error_not_an_empty_string() -> None:
    for base_url, _ in serve(lambda body, n: (200, '{"choices": []}')):
        provider = OpenAICompatProvider(base_url=base_url, model="m", max_retries=0)
        with pytest.raises(ProviderError, match="no choices"):
            provider.complete(REQUEST, repeat_index=0)


def test_an_unreachable_endpoint_is_reported_rather_than_hanging() -> None:
    provider = OpenAICompatProvider(
        base_url="http://127.0.0.1:1/v1", model="m", max_retries=0, timeout=2.0
    )
    with pytest.raises(ProviderError, match="failed after 1 attempts"):
        provider.complete(REQUEST, repeat_index=0)


def test_the_oracle_drives_the_http_provider_end_to_end() -> None:
    """One full verdict over HTTP, so the adapter is exercised in the shape it is used."""
    from mincontext.oracle import Oracle
    from mincontext.predicate import FailurePredicate, PredicateSource
    from mincontext.trace import from_native

    calls = [{"id": "c1", "type": "function", "function": {"name": "cancel_shipment"}}]
    trace = from_native(
        {
            "mincontext_trace_version": "0.1",
            "documents": [{"id": "d1", "text": "A document."}],
            "question": "Where is it?",
        }
    )
    for base_url, received in serve(lambda body, n: (200, ok(content=None, tool_calls=calls))):
        oracle = Oracle(
            trace.tree,
            OpenAICompatProvider(base_url=base_url, model="m"),
            FailurePredicate(
                id="p",
                type="json_path",
                spec={"path": "tool_calls[0].function.name", "equals": "cancel_shipment"},
                source=PredicateSource.CLI,
            ),
            trials=4,
            threshold=3,
            rounds=1,
            stats_mode="kofn",
        )
        result = oracle.evaluate(frozenset(trace.tree.all_ids()), complete=True)
        assert result.reproduced
        assert result.failures == 4
        assert len(received) == 4, "each repeat must be a separate request"

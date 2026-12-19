"""Offline tests for GeminiClient retry, batching and message handling (no network calls)."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from langchain_core.messages import HumanMessage, SystemMessage

from rag.config import Settings
from rag.errors import friendly_error
from rag.gemini_client import GeminiClient, _retry_delay, _status_code


class FakeAPIError(Exception):
    def __init__(self, code: int, message: str = ""):
        self.code = code
        super().__init__(message)


class StubEmbeddings:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls: list[dict] = []

    def embed_documents(self, texts, task_type=None, output_dimensionality=None):
        self.calls.append({"texts": list(texts), "task_type": task_type, "dim": output_dimensionality})
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class _Msg:
    def __init__(self, text: str):
        self.text = text


class StubChat:
    def __init__(self):
        self.invoked = None
        self.streamed = None

    def invoke(self, messages):
        self.invoked = messages
        return _Msg("  hi there  ")

    def stream(self, messages):
        self.streamed = messages
        for text in ("Hel", "", "lo"):
            yield _Msg(text)


class FlakyChat:
    def __init__(self):
        self.calls = 0

    def stream(self, messages):
        self.calls += 1
        if self.calls == 1:
            raise FakeAPIError(503, "UNAVAILABLE")
        yield _Msg("ok")


class BrokenStreamChat:
    def stream(self, messages):
        yield _Msg("partial")
        raise FakeAPIError(503, "UNAVAILABLE")


@pytest.fixture
def client():
    settings = replace(
        Settings(), api_key="unit-test-key", embed_dim=4, embed_batch_size=2,
        embed_min_interval=0.0, max_retries=3,
    )
    return GeminiClient(settings)


@pytest.fixture
def sleeps(monkeypatch):
    recorded: list[float] = []
    monkeypatch.setattr("rag.gemini_client.time.sleep", recorded.append)
    return recorded


# ---------------------------------------------------------------------------- key handling
def test_missing_or_placeholder_key_is_rejected():
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        GeminiClient(replace(Settings(), api_key=""))
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        GeminiClient(replace(Settings(), api_key="   "))
    with pytest.raises(ValueError, match="placeholder"):
        GeminiClient(replace(Settings(), api_key="your_api_key_here"))


# ---------------------------------------------------------------------------- error helpers
def test_status_code_unwraps_langchain_wrapped_errors():
    cause = FakeAPIError(429, "RESOURCE_EXHAUSTED")
    wrapper = RuntimeError("Error embedding content (RESOURCE_EXHAUSTED): 429 RESOURCE_EXHAUSTED")
    wrapper.__cause__ = cause
    assert _status_code(wrapper) == 429
    assert GeminiClient._retryable(wrapper) is True
    assert _status_code(FakeAPIError(400)) == 400
    assert GeminiClient._retryable(FakeAPIError(400)) is False
    assert _status_code(Exception("RESOURCE_EXHAUSTED")) == 429
    assert _status_code(Exception("something unexpected")) is None
    assert GeminiClient._retryable(Exception("something unexpected")) is False


def test_retry_delay_parses_server_hints():
    assert _retry_delay(Exception("Please retry in 3.2s")) == pytest.approx(4.2)
    assert _retry_delay(Exception('{"retryDelay": "12s"}')) == pytest.approx(13.0)
    assert _retry_delay(Exception("nothing to see here")) is None


def test_friendly_error_maps_common_failures():
    assert friendly_error(FakeAPIError(429, "RESOURCE_EXHAUSTED")).startswith("Gemini rate limit / quota exceeded")
    assert friendly_error(Exception("quota exceeded for model")).startswith("Gemini rate limit / quota exceeded")
    assert friendly_error(FakeAPIError(404, "models/foo is not found")).startswith("Model not found")
    assert friendly_error(Exception("models/foo is not found for API version v1beta")).startswith("Model not found")
    assert friendly_error(Exception("API key not valid. Please pass a valid API key.")).startswith(
        "The Gemini API key looks missing or invalid"
    )
    wrapper = RuntimeError("Error embedding content (PERMISSION_DENIED): 403 PERMISSION_DENIED")
    wrapper.__cause__ = FakeAPIError(403)
    assert friendly_error(wrapper).startswith("The Gemini API key looks missing or invalid")
    assert friendly_error(ValueError("something else entirely")) == "something else entirely"


# ---------------------------------------------------------------------------- embeddings
def test_embed_batches_normalises_and_reports_progress(client, sleeps):
    stub = StubEmbeddings([[[3, 4, 0, 0], [0, 0, 0, 0]], [[1, 1, 0, 0]]])
    client._embeddings = stub
    progress: list[tuple[int, int]] = []
    out = client.embed(["a", "b", "c"], task_type="SEMANTIC_SIMILARITY", progress=lambda d, t: progress.append((d, t)))

    assert out.shape == (3, 4) and out.dtype == np.float32
    assert np.allclose(out[0], [0.6, 0.8, 0.0, 0.0])
    assert np.allclose(out[1], [0.0, 0.0, 0.0, 0.0])  # zero vector stays zero
    assert np.allclose(out[2], np.array([1, 1, 0, 0], dtype=np.float32) / np.sqrt(2))
    assert [call["texts"] for call in stub.calls] == [["a", "b"], ["c"]]
    assert all(call["task_type"] == "SEMANTIC_SIMILARITY" and call["dim"] == 4 for call in stub.calls)
    assert progress == [(2, 3), (3, 3)]
    assert sleeps == []  # embed_min_interval is 0 in the fixture
    assert client.embed([]).shape == (0, 4)


def test_embed_throttles_to_min_interval(client, sleeps, monkeypatch):
    client.s = replace(client.s, embed_min_interval=0.7)
    client._embeddings = StubEmbeddings([[[1, 0, 0, 0], [0, 1, 0, 0]], [[0, 0, 1, 0]]])
    client._last_embed_call = 10.0
    monkeypatch.setattr("rag.gemini_client.time.monotonic", lambda: 10.0)
    out = client.embed(["a", "b", "c"])
    assert out.shape == (3, 4)
    assert sleeps == pytest.approx([0.7, 0.7])


def test_embed_rejects_wrong_vector_shape(client, sleeps):
    client.s = replace(client.s, embed_min_interval=0.0)
    client._embeddings = StubEmbeddings([[[1, 0, 0]], [[1, 0, 0, 0]]])  # first batch has dim 3
    with pytest.raises(ValueError, match="expected"):
        client.embed(["a", "b"])


def test_embed_retries_on_429_and_honours_server_delay(client, sleeps):
    client.s = replace(client.s, embed_batch_size=1, max_retries=4)
    stub = StubEmbeddings([
        FakeAPIError(429, "RESOURCE_EXHAUSTED. Please retry in 7.5s"),
        FakeAPIError(429, "RESOURCE_EXHAUSTED"),
        [[1, 0, 0, 0]],
    ])
    client._embeddings = stub
    out = client.embed(["hello"])
    assert np.allclose(out[0], [1, 0, 0, 0])
    assert len(stub.calls) == 3
    # First wait honours the server hint (7.5 + 1.0 safety), then exponential backoff doubles to 4.0.
    assert sleeps == [8.5, 4.0]


def test_non_retryable_error_is_raised_immediately(client, sleeps):
    stub = StubEmbeddings([FakeAPIError(400, "bad request")])
    client._embeddings = stub
    with pytest.raises(FakeAPIError):
        client.embed(["hello"])
    assert len(stub.calls) == 1 and sleeps == []


def test_retries_are_bounded(client, sleeps):
    client.s = replace(client.s, embed_batch_size=1, max_retries=2)
    stub = StubEmbeddings([FakeAPIError(503), FakeAPIError(503)])
    client._embeddings = stub
    with pytest.raises(FakeAPIError):
        client.embed(["hello"])
    assert len(stub.calls) == 2 and sleeps == [2.0]


# ---------------------------------------------------------------------------- generation
def test_generate_and_stream_use_langchain_messages(client):
    stub = StubChat()
    client._chat = stub

    assert client.generate("What is RAG?", system="Be precise.") == "hi there"
    assert [type(message) for message in stub.invoked] == [SystemMessage, HumanMessage]
    assert stub.invoked[0].content == "Be precise." and stub.invoked[1].content == "What is RAG?"

    assert "".join(client.generate_stream("Just answer")) == "Hello"
    assert [type(message) for message in stub.streamed] == [HumanMessage]
    assert stub.streamed[0].content == "Just answer"


def test_stream_retries_before_first_token(client, sleeps):
    stub = FlakyChat()
    client._chat = stub
    assert "".join(client.generate_stream("q")) == "ok"
    assert stub.calls == 2 and sleeps == [2.0]


def test_stream_does_not_retry_after_partial_output(client, sleeps):
    client.s = replace(client.s, max_retries=3)
    client._chat = BrokenStreamChat()
    stream = client.generate_stream("q")
    assert next(stream) == "partial"
    with pytest.raises(FakeAPIError):
        next(stream)
    assert sleeps == []

"""Gemini client: embeddings + generation with free-tier-safe retries.

Built on ``langchain-google-genai`` (which wraps the official ``google-genai`` SDK), so the
client follows the LangChain message interface while keeping the small surface this app needs.
"""
from __future__ import annotations

import logging
import re
import time
from typing import Callable, Iterator, Optional

import numpy as np
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

from .config import Settings

log = logging.getLogger(__name__)

_RETRYABLE_CODES = {429, 500, 502, 503, 504}
_PLACEHOLDER_KEYS = {"your_api_key_here", "your-api-key-here", "paste key", "changeme"}

_RETRY_HINTS = (
    re.compile(r"retry(?:\s+in|ing)?\s*(?:in|after)?\s*([\d.]+)\s*s", re.IGNORECASE),
    re.compile(r"retryDelay[\"'\\\s:]+([\d.]+)s", re.IGNORECASE),
    re.compile(r"Delay\W+([\d.]+)\s*s", re.IGNORECASE),
)


def _exception_chain(exc: BaseException) -> list[BaseException]:
    """Return `exc` and its __cause__/__context__ chain (guarding against cycles)."""
    chain: list[BaseException] = []
    seen: set[int] = set()
    current: Optional[BaseException] = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        chain.append(current)
        current = current.__cause__ or current.__context__
    return chain


def _status_code(exc: BaseException) -> Optional[int]:
    """Best-effort numeric HTTP status for an exception, including wrapped LangChain errors."""
    chain = _exception_chain(exc)
    for item in chain:
        for attr in ("code", "status_code", "status"):
            value = getattr(item, attr, None)
            if isinstance(value, int):
                return value
            if isinstance(value, str):
                upper = value.upper()
                if upper == "RESOURCE_EXHAUSTED":
                    return 429
                if upper in {"INTERNAL", "UNAVAILABLE", "DEADLINE_EXCEEDED", "SERVICE_UNAVAILABLE"}:
                    return 503
    text = " | ".join(str(item) for item in chain)
    for code in (429, 503, 500, 504, 502):
        if re.search(rf"(?<!\d){code}(?!\d)", text):
            return code
    lowered = text.lower()
    if "resource_exhausted" in lowered or "rate limit" in lowered or "quota exceeded" in lowered:
        return 429
    return None


def _retry_delay(exc: BaseException) -> Optional[float]:
    """Honour a server-suggested retry delay when present (plus a small safety margin)."""
    text = " | ".join(str(item) for item in _exception_chain(exc))
    for pattern in _RETRY_HINTS:
        match = pattern.search(text)
        if match:
            try:
                return float(match.group(1)) + 1.0
            except ValueError:
                continue
    return None


class GeminiClient:
    """Small wrapper around LangChain's Gemini chat + embedding models."""

    def __init__(self, settings: Settings):
        key = (settings.api_key or "").strip()
        if not key or key.lower() in _PLACEHOLDER_KEYS:
            raise ValueError(
                "GEMINI_API_KEY is missing or still a placeholder. Put a real key in .env "
                "(see .env.example) or enter it in the app sidebar. Free key: https://aistudio.google.com/apikey"
            )
        self.s = settings
        self.dim = settings.embed_dim
        # NOTE: we do not pass temperature/top_p/top_k. langchain-google-genai omits them
        # automatically for Gemini 3+ models, where Google deprecated those sampling params.
        self._embeddings = GoogleGenerativeAIEmbeddings(
            model=settings.embed_model,
            google_api_key=key,
            output_dimensionality=settings.embed_dim,
        )
        # SDK-level retries are disabled (max_retries=1) so this class owns retry/backoff.
        self._chat = ChatGoogleGenerativeAI(
            model=settings.gen_model,
            google_api_key=key,
            max_retries=1,
        )
        self._last_embed_call = 0.0

    # ------------------------------------------------------------------ retry helpers
    @staticmethod
    def _retryable(exc: BaseException) -> bool:
        return _status_code(exc) in _RETRYABLE_CODES

    @staticmethod
    def _server_delay(exc: BaseException) -> Optional[float]:
        return _retry_delay(exc)

    def _call(self, fn: Callable):
        attempts = max(1, int(self.s.max_retries))
        delay = 2.0
        for attempt in range(attempts):
            try:
                return fn()
            except Exception as exc:  # noqa: BLE001 - classified below
                if attempt == attempts - 1 or not self._retryable(exc):
                    raise
                wait = self._server_delay(exc) or delay
                log.warning(
                    "Gemini API %s - retrying in %.1fs (attempt %d/%d)",
                    _status_code(exc), wait, attempt + 1, attempts,
                )
                time.sleep(wait)
                delay = min(delay * 2, 60.0)
        raise RuntimeError("Retry loop exhausted unexpectedly")

    # ------------------------------------------------------------------ embeddings
    def embed(
        self,
        texts: list[str],
        task_type: str = "RETRIEVAL_DOCUMENT",
        progress: Optional[Callable[[int, int], None]] = None,
    ) -> np.ndarray:
        """Return L2-normalised float32 embeddings, shape (len(texts), dim).

        task_type: RETRIEVAL_DOCUMENT | RETRIEVAL_QUERY | SEMANTIC_SIMILARITY
        """
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        bs = max(1, self.s.embed_batch_size)
        for start in range(0, len(texts), bs):
            batch = texts[start : start + bs]
            wait = self.s.embed_min_interval - (time.monotonic() - self._last_embed_call)
            if wait > 0:
                time.sleep(wait)
            vectors = self._call(
                lambda b=batch: self._embeddings.embed_documents(
                    b, task_type=task_type, output_dimensionality=self.dim
                )
            )
            self._last_embed_call = time.monotonic()
            arr = np.asarray(vectors, dtype=np.float32)
            if arr.ndim != 2 or arr.shape != (len(batch), self.dim):
                raise ValueError(
                    f"Embedding model '{self.s.embed_model}' returned shape {arr.shape}, "
                    f"expected {(len(batch), self.dim)}. Check EMBED_DIM."
                )
            out[start : start + len(batch)] = arr
            if progress:
                progress(min(start + bs, len(texts)), len(texts))

        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms  # truncated MRL embeddings must be re-normalised

    # ------------------------------------------------------------------ generation
    @staticmethod
    def _messages(prompt: str, system: Optional[str]) -> list:
        messages: list = []
        if system:
            messages.append(SystemMessage(content=system))
        messages.append(HumanMessage(content=prompt))
        return messages

    def generate(self, prompt: str, system: Optional[str] = None) -> str:
        messages = self._messages(prompt, system)
        response = self._call(lambda: self._chat.invoke(messages))
        return (getattr(response, "text", None) or "").strip()

    def generate_stream(self, prompt: str, system: Optional[str] = None) -> Iterator[str]:
        messages = self._messages(prompt, system)
        attempts = max(1, int(self.s.max_retries))
        delay = 2.0
        for attempt in range(attempts):
            started = False
            try:
                for chunk in self._chat.stream(messages):
                    text = getattr(chunk, "text", "") or ""
                    if text:
                        started = True
                        yield text
                return
            except Exception as exc:  # noqa: BLE001 - classified below
                # Never retry once partial text has already been shown to the user.
                if started or attempt == attempts - 1 or not self._retryable(exc):
                    raise
                wait = self._server_delay(exc) or delay
                log.warning(
                    "Gemini API %s - retrying stream in %.1fs (attempt %d/%d)",
                    _status_code(exc), wait, attempt + 1, attempts,
                )
                time.sleep(wait)
                delay = min(delay * 2, 60.0)

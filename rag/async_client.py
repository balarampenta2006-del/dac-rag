"""Async Gemini client: embeddings + generation with free-tier-safe retries.

This module provides async-compatible versions of the Gemini client for use
in async contexts (FastAPI, async CLI, background workers, etc.).
"""
from __future__ import annotations

import asyncio
import logging
import re
import time
from typing import AsyncIterator, Awaitable, Callable, Optional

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
    chain: list[BaseException] = []
    seen: set[int] = set()
    current: Optional[BaseException] = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        chain.append(current)
        current = current.__cause__ or current.__context__
    return chain


def _status_code(exc: BaseException) -> Optional[int]:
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
    text = " | ".join(str(item) for item in _exception_chain(exc))
    for pattern in _RETRY_HINTS:
        match = pattern.search(text)
        if match:
            try:
                return float(match.group(1)) + 1.0
            except ValueError:
                continue
    return None


class AsyncGeminiClient:
    """Async wrapper around LangChain's Gemini chat + embedding models."""

    def __init__(self, settings: Settings):
        key = (settings.api_key or "").strip()
        if not key or key.lower() in _PLACEHOLDER_KEYS:
            raise ValueError(
                "GEMINI_API_KEY is missing or still a placeholder. Put a real key in .env "
                "(see .env.example) or enter it in the app sidebar. Free key: https://aistudio.google.com/apikey"
            )
        self.s = settings
        self.dim = settings.embed_dim
        # LangChain's async methods
        self._embeddings = GoogleGenerativeAIEmbeddings(
            model=settings.embed_model,
            google_api_key=key,
            output_dimensionality=settings.embed_dim,
        )
        self._chat = ChatGoogleGenerativeAI(
            model=settings.gen_model,
            google_api_key=key,
            max_retries=1,
        )
        self._last_embed_call = 0.0
        self._embed_lock = asyncio.Lock()

    # ------------------------------------------------------------------ retry helpers
    @staticmethod
    def _retryable(exc: BaseException) -> bool:
        return _status_code(exc) in _RETRYABLE_CODES

    @staticmethod
    def _server_delay(exc: BaseException) -> Optional[float]:
        return _retry_delay(exc)

    async def _call(self, fn: Callable[[], Awaitable]):
        attempts = max(1, int(self.s.max_retries))
        delay = 2.0
        for attempt in range(attempts):
            try:
                return await fn()
            except Exception as exc:  # noqa: BLE001
                if attempt == attempts - 1 or not self._retryable(exc):
                    raise
                wait = self._server_delay(exc) or delay
                log.warning(
                    "Gemini API %s - retrying in %.1fs (attempt %d/%d)",
                    _status_code(exc), wait, attempt + 1, attempts,
                )
                await asyncio.sleep(wait)
                delay = min(delay * 2, 60.0)
        raise RuntimeError("Retry loop exhausted unexpectedly")

    # ------------------------------------------------------------------ embeddings
    async def embed(
        self,
        texts: list[str],
        task_type: str = "RETRIEVAL_DOCUMENT",
        progress: Optional[Callable[[int, int], Awaitable[None]]] = None,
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

            # Rate limiting
            async with self._embed_lock:
                wait = self.s.embed_min_interval - (time.monotonic() - self._last_embed_call)
                if wait > 0:
                    await asyncio.sleep(wait)
                self._last_embed_call = time.monotonic()

            vectors = await self._call(
                lambda b=batch: self._embeddings.aembed_documents(
                    b, task_type=task_type, output_dimensionality=self.dim
                )
            )
            arr = np.asarray(vectors, dtype=np.float32)
            if arr.ndim != 2 or arr.shape != (len(batch), self.dim):
                raise ValueError(
                    f"Embedding model '{self.s.embed_model}' returned shape {arr.shape}, "
                    f"expected {(len(batch), self.dim)}. Check EMBED_DIM."
                )
            out[start : start + len(batch)] = arr

            if progress:
                await progress(min(start + bs, len(texts)), len(texts))

        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms

    async def embed_query(self, text: str, task_type: str = "RETRIEVAL_QUERY") -> np.ndarray:
        """Embed a single query text."""
        result = await self.embed([text], task_type)
        return result[0]

    # ------------------------------------------------------------------ generation
    @staticmethod
    def _messages(prompt: str, system: Optional[str]) -> list:
        messages: list = []
        if system:
            messages.append(SystemMessage(content=system))
        messages.append(HumanMessage(content=prompt))
        return messages

    async def generate(self, prompt: str, system: Optional[str] = None) -> str:
        messages = self._messages(prompt, system)
        response = await self._call(lambda: self._chat.ainvoke(messages))
        return (getattr(response, "text", None) or "").strip()

    async def generate_stream(self, prompt: str, system: Optional[str] = None) -> AsyncIterator[str]:
        messages = self._messages(prompt, system)
        attempts = max(1, int(self.s.max_retries))
        delay = 2.0

        for attempt in range(attempts):
            started = False
            try:
                async for chunk in self._chat.astream(messages):
                    text = getattr(chunk, "text", "") or ""
                    if text:
                        started = True
                        yield text
                return
            except Exception as exc:  # noqa: BLE001
                if started or attempt == attempts - 1 or not self._retryable(exc):
                    raise
                wait = self._server_delay(exc) or delay
                log.warning(
                    "Gemini API %s - retrying stream in %.1fs (attempt %d/%d)",
                    _status_code(exc), wait, attempt + 1, attempts,
                )
                await asyncio.sleep(wait)
                delay = min(delay * 2, 60.0)


# ---------------------------------------------------------------------------
# Embedding Cache (SQLite-based persistent cache)
# ---------------------------------------------------------------------------

import hashlib
import sqlite3
import threading
from pathlib import Path
from typing import Any


class EmbeddingCache:
    """Thread-safe persistent embedding cache using SQLite."""

    def __init__(self, path: str | Path, max_entries: int = 10000):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.max_entries = max_entries
        self.conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode = WAL")
        self.lock = threading.RLock()
        self._init_db()

    def _init_db(self) -> None:
        with self.lock:
            self.conn.executescript("""
                CREATE TABLE IF NOT EXISTS embeddings (
                    key TEXT PRIMARY KEY,
                    model TEXT NOT NULL,
                    task_type TEXT NOT NULL,
                    dim INTEGER NOT NULL,
                    vector BLOB NOT NULL,
                    created_at INTEGER NOT NULL,
                    access_count INTEGER DEFAULT 0,
                    last_accessed INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_model_task_dim ON embeddings(model, task_type, dim);
            """)
            self.conn.commit()

    def _make_key(self, text: str, model: str, task_type: str, dim: int) -> str:
        content = f"{model}|{task_type}|{dim}|{text}"
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    def get(self, text: str, model: str, task_type: str, dim: int) -> Optional[np.ndarray]:
        key = self._make_key(text, model, task_type, dim)
        now = int(time.time())
        with self.lock:
            row = self.conn.execute(
                "SELECT vector FROM embeddings WHERE key = ?",
                (key,)
            ).fetchone()
            if row:
                self.conn.execute(
                    "UPDATE embeddings SET access_count = access_count + 1, last_accessed = ? WHERE key = ?",
                    (now, key)
                )
                self.conn.commit()
                return np.frombuffer(row[0], dtype=np.float32)
        return None

    def set(self, text: str, model: str, task_type: str, dim: int, vector: np.ndarray) -> None:
        key = self._make_key(text, model, task_type, dim)
        now = int(time.time())
        with self.lock:
            self.conn.execute(
                """INSERT INTO embeddings(key, model, task_type, dim, vector, created_at, last_accessed)
                   VALUES(?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(key) DO UPDATE SET
                       vector = excluded.vector,
                       access_count = access_count + 1,
                       last_accessed = excluded.last_accessed""",
                (key, model, task_type, dim, vector.tobytes(), now, now)
            )
            self.conn.commit()
            self._evict_if_needed()

    def _evict_if_needed(self) -> None:
        count = self.conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
        if count > self.max_entries:
            # Remove least recently used entries
            to_remove = count - self.max_entries
            self.conn.execute(
                f"DELETE FROM embeddings WHERE key IN (SELECT key FROM embeddings ORDER BY last_accessed ASC LIMIT {to_remove})"
            )
            self.conn.commit()

    def close(self) -> None:
        with self.lock:
            self.conn.close()


# Global cache instance (lazy loaded)
_embedding_cache: Optional[EmbeddingCache] = None


def get_embedding_cache(settings: Settings) -> Optional[EmbeddingCache]:
    global _embedding_cache
    if not settings.cache.embeddings.enabled:
        return None
    if _embedding_cache is None:
        _embedding_cache = EmbeddingCache(settings.cache.embeddings.path, settings.cache.embeddings.max_entries)
    return _embedding_cache


class CachedAsyncGeminiClient(AsyncGeminiClient):
    """AsyncGeminiClient with embedding cache."""

    def __init__(self, settings: Settings):
        super().__init__(settings)
        self._cache = get_embedding_cache(settings)

    async def embed(
        self,
        texts: list[str],
        task_type: str = "RETRIEVAL_DOCUMENT",
        progress: Optional[Callable[[int, int], Awaitable[None]]] = None,
    ) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        if self._cache is None:
            return await super().embed(texts, task_type, progress)

        # Check cache for each text
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        to_embed: list[tuple[int, str]] = []  # (index, text)

        for i, text in enumerate(texts):
            cached = self._cache.get(text, self.s.embed_model, task_type, self.dim)
            if cached is not None:
                out[i] = cached
            else:
                to_embed.append((i, text))

        if not to_embed:
            if progress:
                await progress(len(texts), len(texts))
            return out

        # Embed uncached texts
        uncached_texts = [t for _, t in to_embed]
        embeddings = await super().embed(uncached_texts, task_type)

        # Store in cache and fill output
        for (idx, _), emb in zip(to_embed, embeddings):
            out[idx] = emb
            # We need the original text for caching
            original_text = texts[idx]
            self._cache.set(original_text, self.s.embed_model, task_type, self.dim, emb)

        if progress:
            await progress(len(texts), len(texts))

        return out


__all__ = [
    "AsyncGeminiClient",
    "CachedAsyncGeminiClient",
    "EmbeddingCache",
    "get_embedding_cache",
]
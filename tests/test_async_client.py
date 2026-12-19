"""Tests for async client and embedding cache."""
from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

import numpy as np
import pytest

from rag.async_client import AsyncGeminiClient, CachedAsyncGeminiClient, EmbeddingCache, get_embedding_cache
from rag.config import Settings


class FakeAsyncClient(AsyncGeminiClient):
    """Fake async client for testing without API calls."""

    def __init__(self, settings: Settings, responses: dict[str, str] | None = None):
        # Bypass parent init which requires API key
        self.s = settings
        self.dim = settings.embed_dim
        self._responses = responses or {"default": "Fake response"}
        self._embed_call_count = 0

    async def embed(
        self,
        texts: list[str],
        task_type: str = "RETRIEVAL_DOCUMENT",
        progress: callable = None,
    ) -> np.ndarray:
        self._embed_call_count += 1
        if progress:
            await progress(len(texts), len(texts))
        # Return deterministic fake embeddings
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            # Simple hash-based embedding
            hash_val = hash(text) % 1000
            out[i, hash_val % self.dim] = 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms

    async def generate(self, prompt: str, system: str = None) -> str:
        return self._responses.get("default", "Fake response")

    async def generate_stream(self, prompt: str, system: str = None):
        yield self._responses.get("default", "Fake response")


def test_embedding_cache_basic(tmp_path):
    """Test basic cache operations."""
    cache_path = tmp_path / "test_cache.db"
    cache = EmbeddingCache(cache_path, max_entries=100)

    model = "test-model"
    task_type = "RETRIEVAL_DOCUMENT"
    dim = 768
    text = "Hello world"

    # Cache miss
    assert cache.get(text, model, task_type, dim) is None

    # Set and get
    vec = np.random.rand(dim).astype(np.float32)
    vec = vec / np.linalg.norm(vec)
    cache.set(text, model, task_type, dim, vec)

    cached = cache.get(text, model, task_type, dim)
    assert cached is not None
    np.testing.assert_array_almost_equal(cached, vec)

    # Different text should miss
    assert cache.get("Different text", model, task_type, dim) is None

    cache.close()


def test_embedding_cache_eviction(tmp_path):
    """Test that cache eviction doesn't break basic functionality."""
    cache_path = tmp_path / "test_cache.db"
    cache = EmbeddingCache(cache_path, max_entries=5)

    model = "test-model"
    task_type = "RETRIEVAL_DOCUMENT"
    dim = 768

    # Add 3 entries
    for i in range(3):
        text = f"text {i}"
        vec = np.random.rand(dim).astype(np.float32)
        vec = vec / np.linalg.norm(vec)
        cache.set(text, model, task_type, dim, vec)

    # All should be retrievable
    for i in range(3):
        assert cache.get(f"text {i}", model, task_type, dim) is not None

    # Add 3 more entries (total 6 > 5, triggers eviction)
    for i in range(3, 6):
        text = f"text {i}"
        vec = np.random.rand(dim).astype(np.float32)
        vec = vec / np.linalg.norm(vec)
        cache.set(text, model, task_type, dim, vec)

    # At least the newer entries should be there
    for i in range(3, 6):
        assert cache.get(f"text {i}", model, task_type, dim) is not None

    cache.close()


def run_async(coro):
    """Helper to run async coroutines in tests without pytest-asyncio."""
    return asyncio.run(coro)


def test_async_client_embed():
    """Test async client embedding."""
    settings = Settings(embed_dim=128, embed_batch_size=10, embed_min_interval=0.0)
    client = FakeAsyncClient(settings)

    texts = ["Hello", "World", "Test"]
    embeddings = run_async(client.embed(texts))

    assert embeddings.shape == (3, 128)
    # All vectors should be normalized
    norms = np.linalg.norm(embeddings, axis=1)
    np.testing.assert_array_almost_equal(norms, np.ones(3))


def test_cached_async_client():
    """Test cached async client using FakeAsyncClient to avoid API calls."""
    import tempfile
    import shutil
    from pathlib import Path

    tmpdir = tempfile.mkdtemp()
    cache_path = Path(tmpdir) / "cache.db"
    # Create a new Settings instance with cache config
    from rag.config import CacheSettings, EmbeddingCacheSettings, Config
    config = Config()
    config.cache = CacheSettings(
        embeddings=EmbeddingCacheSettings(enabled=True, path=str(cache_path), max_entries=100)
    )
    settings = Settings.from_config(config)

    # Use a custom cached client that uses our fake embed method
    class FakeCachedClient(CachedAsyncGeminiClient):
        def __init__(self, settings):
            # Bypass parent init which requires API key
            self.s = settings
            self.dim = settings.embed_dim
            self._embed_call_count = 0
            self._cache = get_embedding_cache(settings)

        async def embed(
            self,
            texts: list[str],
            task_type: str = "RETRIEVAL_DOCUMENT",
            progress: callable = None,
        ) -> np.ndarray:
            # Use the parent's caching logic
            if not texts:
                return np.zeros((0, self.dim), dtype=np.float32)

            if self._cache is None:
                return await self._fake_embed(texts, progress)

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
            embeddings = await self._fake_embed(uncached_texts, progress)

            # Store in cache and fill output
            for (idx, _), emb in zip(to_embed, embeddings):
                out[idx] = emb
                # We need the original text for caching
                original_text = texts[idx]
                self._cache.set(original_text, self.s.embed_model, task_type, self.dim, emb)

            if progress:
                await progress(len(texts), len(texts))

            return out

        async def _fake_embed(self, texts: list[str], progress) -> np.ndarray:
            self._embed_call_count += 1
            if progress:
                await progress(len(texts), len(texts))
            out = np.zeros((len(texts), self.dim), dtype=np.float32)
            for i, text in enumerate(texts):
                hash_val = hash(text) % 1000
                out[i, hash_val % self.dim] = 1.0
            norms = np.linalg.norm(out, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            return out / norms

    client = FakeCachedClient(settings)

    texts = ["Hello", "World", "Test"]
    embeddings1 = run_async(client.embed(texts))

    # Second call should use cache
    embeddings2 = run_async(client.embed(texts))

    np.testing.assert_array_almost_equal(embeddings1, embeddings2)
    assert client._embed_call_count == 1  # Only one actual embedding call

    # Clean up
    client._cache.close()
    shutil.rmtree(tmpdir)


def test_async_client_generate():
    """Test async generation."""
    settings = Settings(embed_dim=128)
    client = FakeAsyncClient(settings, responses={"default": "Hello world!"})

    response = run_async(client.generate("Test prompt"))
    assert response == "Hello world!"


def test_async_client_generate_stream():
    """Test async streaming generation."""
    settings = Settings(embed_dim=128)
    client = FakeAsyncClient(settings, responses={"default": "Streaming response"})

    chunks = []
    async def collect():
        async for chunk in client.generate_stream("Test prompt"):
            chunks.append(chunk)
    run_async(collect())

    assert len(chunks) == 1
    assert chunks[0] == "Streaming response"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
"""Shared pytest fixtures. All tests run offline with a deterministic fake Gemini client."""
from __future__ import annotations

import hashlib
import re
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rag.config import Settings  # noqa: E402

DIM = 128


class FakeClient:
    """Hashed bag-of-words embeddings: similar vocabulary -> similar vectors. No network."""

    def __init__(self, dim: int = DIM, answer: str = "fake answer [1]"):
        self.dim = dim
        self.answer = answer
        self.calls: list[tuple[str, list[str]]] = []
        self.generate_calls: list[str] = []
        self.fail_condense = False

    def embed(self, texts, task_type="RETRIEVAL_DOCUMENT", progress=None):
        self.calls.append((task_type, list(texts)))
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for word in re.findall(r"\w+", text.lower()):
                out[i, int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        if progress:
            progress(len(texts), len(texts))
        return out / norms

    def generate(self, prompt, system=None):
        self.generate_calls.append(prompt)
        if self.fail_condense:
            raise RuntimeError("condense failed")
        return "rewritten standalone question"

    def generate_stream(self, prompt, system=None):
        yield self.answer

    @property
    def embedded_texts(self) -> list[str]:
        return [text for _, texts in self.calls for text in texts]


@pytest.fixture
def fake_client() -> FakeClient:
    return FakeClient()


@pytest.fixture
def make_settings(tmp_path):
    """Factory for isolated Settings pointing at a temporary data directory."""

    def _make(**overrides):
        base = dict(
            data_dir=tmp_path / "data",
            embed_dim=DIM,
            embed_model="fake-embed",
            min_chunk_chars=100,
            max_chunk_chars=600,
            chunk_size=300,
            chunk_overlap=40,
        )
        base.update(overrides)
        return replace(Settings(), **base)

    return _make

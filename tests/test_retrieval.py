"""Tests for retrieval modes: dense, BM25, hybrid fusion (RRF / weighted) and MMR."""
from __future__ import annotations

import numpy as np
import pytest

from rag.retrieval import HybridRetriever, Hit, tokenize
from rag.store import VectorStore

DOCS = {
    "animals.md": ["Cats purr softly. Kittens chase yarn balls."],
    "cars.md": ["Engines burn fuel. Cars need oil changes and tyres."],
    "errors.md": ["Error code E-4021 means the vector index failed to load. Restart the service."],
    "fusion.md": ["Reciprocal Rank Fusion merges dense and keyword rankings using ranks."],
}


def _populate(store: VectorStore, client, texts_by_doc: dict[str, list[str]]) -> None:
    for name, texts in texts_by_doc.items():
        vectors = client.embed(texts, "RETRIEVAL_DOCUMENT")
        pieces = [
            {"chunk_idx": i, "page": None, "section": None, "text": text}
            for i, text in enumerate(texts)
        ]
        store.add_document(name, f"sha-{name}", pieces, vectors, ingest_sig="sig", chunker="fixed")


@pytest.fixture
def corpus(make_settings, fake_client):
    s = make_settings(top_k=4)
    store = VectorStore(s.index_dir, s.embed_dim, "fake-embed")
    _populate(store, fake_client, DOCS)
    retriever = HybridRetriever(store, fake_client, s)
    yield s, store, fake_client, retriever
    store.close()


def test_tokenize_drops_stopwords():
    assert tokenize("What is the error E-4021 in the index?") == ["error", "e", "4021", "index"]
    assert tokenize("the and of") == []


def test_dense_mode(corpus):
    _, _, _, retriever = corpus
    hits = retriever.retrieve("kittens chase yarn", mode="dense", top_k=2)
    assert len(hits) == 2
    assert hits[0].chunk.doc_name == "animals.md"
    assert [hit.dense_rank for hit in hits] == [1, 2]
    assert all(isinstance(hit, Hit) and hit.dense_score is not None for hit in hits)
    assert all(hit.bm25_rank is None and hit.bm25_score is None for hit in hits)
    assert hits[0].score >= hits[1].score


def test_bm25_mode_matches_exact_identifiers(corpus):
    _, _, _, retriever = corpus
    hits = retriever.retrieve("E-4021", mode="bm25", top_k=3)
    assert hits and "E-4021" in hits[0].chunk.text
    assert hits[0].bm25_rank == 1 and hits[0].bm25_score > 0
    assert all(hit.dense_rank is None and hit.dense_score is None for hit in hits)
    # A query of only stopwords finds nothing in keyword mode.
    assert retriever.retrieve("what is the", mode="bm25") == []


@pytest.mark.parametrize("fusion", ["rrf", "weighted"])
@pytest.mark.parametrize("alpha", [0.0, 0.3, 0.5, 0.8, 1.0])
def test_hybrid_mode_scores(corpus, fusion, alpha):
    s, _, _, retriever = corpus
    query = "Reciprocal Rank Fusion merges rankings"
    hits = retriever.retrieve(query, mode="hybrid", fusion=fusion, alpha=alpha, top_k=3)
    assert hits
    assert hits[0].chunk.doc_name == "fusion.md"
    assert [hit.score for hit in hits] == sorted((hit.score for hit in hits), reverse=True)

    if alpha == 0.0:
        assert all(hit.dense_rank is None for hit in hits)
    elif alpha == 1.0:
        assert all(hit.bm25_rank is None for hit in hits)
    if fusion == "rrf":
        for hit in hits:
            expected = 0.0
            if hit.dense_rank:
                expected += alpha / (s.rrf_k + hit.dense_rank)
            if hit.bm25_rank:
                expected += (1.0 - alpha) / (s.rrf_k + hit.bm25_rank)
            assert hit.score == pytest.approx(expected)
    else:
        assert all(0.0 <= hit.score <= 1.0 for hit in hits)
        if alpha == 0.0:
            assert hits[0].score == pytest.approx(1.0)


def test_hybrid_ranks_combine_both_signals(corpus):
    _, _, _, retriever = corpus
    hits = retriever.retrieve("Reciprocal Rank Fusion merges rankings", mode="hybrid", top_k=4)
    assert hits[0].dense_rank is not None and hits[0].bm25_rank is not None
    assert retriever.s.mode == "hybrid"  # default mode when none is passed
    default_hits = retriever.retrieve("Reciprocal Rank Fusion merges rankings", top_k=4)
    assert [hit.chunk.id for hit in default_hits] == [hit.chunk.id for hit in hits]


def test_invalid_options_and_empty_queries(corpus):
    _, store, _, retriever = corpus
    with pytest.raises(ValueError, match="Unknown retrieval mode"):
        retriever.retrieve("cats", mode="nope")
    with pytest.raises(ValueError, match="Unknown fusion"):
        retriever.retrieve("cats", mode="hybrid", fusion="nope")
    with pytest.raises(ValueError, match="alpha"):
        retriever.retrieve("cats", mode="hybrid", alpha=1.5)
    with pytest.raises(ValueError, match="mmr_lambda"):
        retriever.retrieve("cats", mode="mmr", mmr_lambda=-0.1)
    assert retriever.retrieve("cats", top_k=0) == []
    assert retriever.retrieve("   ") == []
    assert retriever.retrieve("anything", mode="bm25", top_k=0) == []
    store.clear()
    assert retriever.retrieve("cats", mode="dense") == []
    assert retriever.retrieve("cats", mode="bm25") == []
    assert retriever.retrieve("cats", mode="hybrid") == []
    assert retriever.retrieve("cats", mode="mmr") == []


def test_bm25_cache_is_invalidated_after_corpus_change(corpus):
    _, store, client, retriever = corpus
    assert retriever.retrieve("quantum entanglement", mode="bm25") == []
    pieces = [{"chunk_idx": 0, "page": None, "section": None, "text": "Quantum entanglement baffles physicists."}]
    store.add_document("quantum.md", "sha-q", pieces, client.embed([pieces[0]["text"]]), ingest_sig="sig")
    hits = retriever.retrieve("quantum entanglement", mode="bm25")
    assert hits and hits[0].chunk.doc_name == "quantum.md"


class StaticClient:
    """Always returns the same query vector, so cosine rankings are fully controlled."""

    def __init__(self, vector):
        self.vector = np.asarray(vector, dtype=np.float32)

    def embed(self, texts, task_type="RETRIEVAL_QUERY", progress=None):
        return np.vstack([self.vector for _ in texts])


def test_mmr_balances_relevance_and_diversity(make_settings):
    s = make_settings(embed_dim=4, top_k=2)
    store = VectorStore(s.index_dir, 4, "fake-embed")

    def unit(*values):
        vec = np.asarray(values, dtype=np.float32)
        return vec / np.linalg.norm(vec)

    vectors = {
        "d1.md": unit(1.0, 0.0, 0.0, 0.0),
        "d2.md": unit(0.98, 0.2, 0.0, 0.0),  # near-duplicate of d1
        "d3.md": unit(0.6, 0.8, 0.0, 0.0),   # distinct but still similar to the query
    }
    for name, vector in vectors.items():
        pieces = [{"chunk_idx": 0, "page": None, "section": None, "text": f"text of {name}"}]
        store.add_document(name, f"sha-{name}", pieces, vector[None, :], ingest_sig="sig")

    retriever = HybridRetriever(store, StaticClient([1.0, 0.0, 0.0, 0.0]), s)
    relevance_only = retriever.retrieve("query", mode="mmr", top_k=2, mmr_lambda=1.0)
    assert [hit.chunk.doc_name for hit in relevance_only] == ["d1.md", "d2.md"]
    assert [hit.dense_rank for hit in relevance_only] == [1, 2]
    assert relevance_only[0].score == pytest.approx(1.0)
    assert all(hit.bm25_rank is None for hit in relevance_only)

    diverse = retriever.retrieve("query", mode="mmr", top_k=2, mmr_lambda=0.0)
    assert [hit.chunk.doc_name for hit in diverse] == ["d1.md", "d3.md"]

    everything = retriever.retrieve("query", mode="mmr", top_k=3, mmr_lambda=0.5)
    assert len(everything) == 3 and len({hit.chunk.id for hit in everything}) == 3
    store.close()


def test_hit_to_dict_serialises_metadata(corpus):
    _, _, _, retriever = corpus
    hit = retriever.retrieve("Reciprocal Rank Fusion", mode="dense", top_k=1)[0]
    data = hit.to_dict(1)
    assert data["n"] == 1 and data["source"] == "fusion.md"
    assert data["section"] is None and data["page"] is None
    assert data["dense_rank"] == 1 and data["bm25_rank"] is None
    assert isinstance(data["score"], float) and isinstance(data["text"], str)

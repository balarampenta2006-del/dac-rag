"""Tests for golden-set loading and retrieval evaluation (hit@k, MRR)."""
from __future__ import annotations

import json

import pytest

from rag.evaluation import GoldenItem, evaluate_retrieval, first_hit_rank, load_golden
from rag.retrieval import Hit, HybridRetriever
from rag.store import Chunk, VectorStore


def _hit(text: str, doc: str = "doc.md") -> Hit:
    chunk = Chunk(id=1, doc_id=1, doc_name=doc, chunk_idx=0, page=None, text=text)
    return Hit(chunk=chunk, score=0.5)


def test_load_golden_valid_and_invalid(tmp_path):
    path = tmp_path / "golden.json"
    path.write_text(
        json.dumps([
            {"question": "Q1", "expected": "Answer"},
            {"question": "Q2", "expected": ["First", "Second"]},
        ]),
        encoding="utf-8",
    )
    items = load_golden(path)
    assert items == [
        GoldenItem("Q1", ["answer"]),
        GoldenItem("Q2", ["first", "second"]),
    ]

    for payload in ([], {}, [{"question": "no expected"}], [{"expected": "x"}], [{"question": "q", "expected": []}]):
        path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError):
            load_golden(path)

    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError):
        load_golden(path)
    with pytest.raises(FileNotFoundError):
        load_golden(tmp_path / "missing.json")


def test_first_hit_rank_is_case_insensitive_and_one_based():
    hits = [_hit("Cats purr softly."), _hit("Engines burn diesel fuel.")]
    assert first_hit_rank(hits, ["cats"]) == 1
    assert first_hit_rank(hits, ["FUEL"]) == 2
    assert first_hit_rank(hits, ["dogs"]) is None
    assert first_hit_rank([], ["anything"]) is None


def test_evaluate_retrieval_reports_hit_rate_and_mrr(make_settings, fake_client):
    s = make_settings(top_k=3)
    store = VectorStore(s.index_dir, s.embed_dim, "fake-embed")
    docs = {
        "apples.md": "Apples are red and sweet fruit.",
        "engines.md": "Engines burn diesel fuel.",
        "ocean.md": "Whales live in the ocean.",
    }
    for name, text in docs.items():
        pieces = [{"chunk_idx": 0, "page": None, "section": None, "text": text}]
        store.add_document(name, f"sha-{name}", pieces, fake_client.embed([text]), ingest_sig="sig")
    retriever = HybridRetriever(store, fake_client, s)
    golden = [
        GoldenItem("What color are red apples?", ["red and sweet"]),
        GoldenItem("Where do whales live?", ["ocean"]),
        GoldenItem("What is the quantum flux?", ["quantum"]),
    ]

    results = evaluate_retrieval(retriever, golden, k=1, modes=("dense", "bm25", "hybrid", "mmr"))
    assert [result.mode for result in results] == ["dense", "bm25", "hybrid", "mmr"]
    for result in results:
        assert result.total == 3 and result.hits == 2
        assert result.hit_rate == pytest.approx(2 / 3)
        assert result.mrr == pytest.approx(2 / 3)
        assert len(result.misses) == 1
        assert result.misses[0]["question"] == "What is the quantum flux?"
    store.close()


def test_evaluate_retrieval_forwards_fusion_and_alpha(make_settings, fake_client):
    s = make_settings(top_k=3)
    store = VectorStore(s.index_dir, s.embed_dim, "fake-embed")
    text = "Reciprocal Rank Fusion merges rankings."
    pieces = [{"chunk_idx": 0, "page": None, "section": None, "text": text}]
    store.add_document("fusion.md", "sha", pieces, fake_client.embed([text]), ingest_sig="sig")
    retriever = HybridRetriever(store, fake_client, s)
    golden = [GoldenItem("What does Reciprocal Rank Fusion do?", ["merges rankings"])]
    results = evaluate_retrieval(retriever, golden, k=1, modes=("hybrid",), alpha=0.4, fusion="weighted")
    assert results[0].hits == 1 and results[0].mrr == pytest.approx(1.0) and results[0].misses == []
    store.close()

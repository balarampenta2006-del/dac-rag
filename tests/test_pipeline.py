"""Tests for ingestion and RAG pipelines (offline, using FakeClient)."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from rag.chunking import chunking_signature
from rag.pipeline import SYSTEM_PROMPT, IngestionPipeline, RAGPipeline, sha256_file
from rag.retrieval import Hit
from rag.store import Chunk, VectorStore

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "data" / "sample" / "rag_overview.md"


def _store(settings):
    return VectorStore(settings.index_dir, settings.embed_dim, "fake-embed")


def test_recursive_ingestion_dedupe_and_config_aware_reingest(make_settings, fake_client):
    s = make_settings(chunker="recursive", chunk_size=300, chunk_overlap=40)
    store = _store(s)
    pipeline = IngestionPipeline(store, fake_client, s)

    events: list[tuple[str, float]] = []
    result = pipeline.ingest_path(SAMPLE, progress=lambda stage, frac: events.append((stage, frac)))
    assert result.name == "rag_overview.md" and result.status == "ingested" and result.n_chunks >= 4
    assert events[0] == ("Reading file", 0.02)
    assert events[-1] == ("Done", 1.0)
    fractions = [frac for _, frac in events]
    assert fractions == sorted(fractions)
    assert sha256_file(SAMPLE) == store.get_document("rag_overview.md")["sha256"]

    stats = store.stats()
    assert stats["documents"] == 1 and stats["chunks"] == result.n_chunks and stats["vectors"] == result.n_chunks
    doc = store.get_document("rag_overview.md")
    assert doc["chunker"] == "recursive" and doc["ingest_sig"] == chunking_signature(s)
    # Recursive chunking only needs the final document embedding call.
    assert {task_type for task_type, _ in fake_client.calls} == {"RETRIEVAL_DOCUMENT"}

    # Unchanged file + unchanged chunking config -> skipped.
    assert pipeline.ingest_path(SAMPLE).status == "skipped"
    # Force always re-ingests.
    assert pipeline.ingest_path(SAMPLE, force=True).status == "ingested"
    # Changed chunking config -> re-ingested automatically and replaces the old document.
    s2 = replace(s, chunk_size=500)
    result2 = IngestionPipeline(store, fake_client, s2).ingest_path(SAMPLE)
    assert result2.status == "ingested"
    assert store.stats()["documents"] == 1
    doc = store.get_document("rag_overview.md")
    assert doc["ingest_sig"] == chunking_signature(s2) and doc["n_chunks"] == result2.n_chunks
    store.close()


def test_semantic_ingestion_uses_similarity_and_document_embeddings(make_settings, fake_client):
    s = make_settings(chunker="semantic", min_chunk_chars=80, max_chunk_chars=500)
    store = _store(s)
    result = IngestionPipeline(store, fake_client, s).ingest_path(SAMPLE)
    assert result.status == "ingested" and result.n_chunks >= 2
    task_types = [task_type for task_type, _ in fake_client.calls]
    assert task_types[0] == "SEMANTIC_SIMILARITY"
    assert task_types[-1] == "RETRIEVAL_DOCUMENT"
    assert store.stats()["chunks"] == result.n_chunks
    store.close()


def test_ingestion_empty_and_error_files(make_settings, fake_client, tmp_path):
    s = make_settings(chunker="recursive")
    store = _store(s)
    pipeline = IngestionPipeline(store, fake_client, s)

    empty = tmp_path / "empty.txt"
    empty.write_text("   \n\n \t ", encoding="utf-8")
    result = pipeline.ingest_path(empty)
    assert result.status == "empty" and result.n_chunks == 0
    assert store.stats()["documents"] == 0 and store.stats()["chunks"] == 0

    bad = tmp_path / "data.xyz"
    bad.write_text("a,b", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported file type"):
        pipeline.ingest_path(bad)
    with pytest.raises(FileNotFoundError):
        pipeline.ingest_path(tmp_path / "missing.md")
    store.close()


def test_rag_pipeline_retrieval_prompt_and_generation(make_settings, fake_client):
    s = make_settings(chunker="recursive", top_k=3)
    store = _store(s)
    IngestionPipeline(store, fake_client, s).ingest_path(SAMPLE)
    rag = RAGPipeline(store, fake_client, s)

    hits = rag.retrieve("Reciprocal Rank Fusion", top_k=3)
    assert hits and all(hit.chunk.doc_name == "rag_overview.md" for hit in hits)
    assert any("Reciprocal Rank Fusion" in hit.chunk.text for hit in hits)

    prompt = RAGPipeline.build_prompt("What is RRF?", hits)
    assert prompt.startswith("Context excerpts:\n[1] Source: rag_overview.md")
    assert hits[0].chunk.text in prompt
    assert prompt.endswith("Question: What is RRF?\n\nAnswer:")
    assert SYSTEM_PROMPT.startswith("You are a precise assistant")

    assert "".join(rag.stream_answer("What is RRF?", hits)) == "fake answer [1]"
    assert "couldn't find" in "".join(rag.stream_answer("anything", []))

    # Follow-up rewriting.
    assert rag.condense_question("follow-up", []) == "follow-up"
    assert fake_client.generate_calls == []
    history = [
        {"role": "user", "content": "What is RRF?"},
        {"role": "assistant", "content": "Reciprocal Rank Fusion merges rankings."},
    ]
    assert rag.condense_question("and its formula?", history) == "rewritten standalone question"
    assert "and its formula?" in fake_client.generate_calls[-1]
    assert "Reciprocal Rank Fusion merges rankings." in fake_client.generate_calls[-1]
    # Errors during rewriting fall back to the raw question.
    fake_client.fail_condense = True
    assert rag.condense_question("and its formula?", history) == "and its formula?"
    store.close()


def test_build_prompt_includes_page_section_and_history():
    chunk = Chunk(
        id=1, doc_id=1, doc_name="handbook.md", chunk_idx=0, page=2,
        text="Up to 5 days may be carried over.", section="Leave Policy > Carry-over",
    )
    hit = Hit(chunk=chunk, score=0.9, dense_rank=1, bm25_rank=2)
    prompt = RAGPipeline.build_prompt(
        "How many days carry over?", [hit], history=[{"role": "user", "content": "earlier question"}]
    )
    assert "[1] Source: handbook.md (page 2, section: Leave Policy > Carry-over)" in prompt
    assert "Recent conversation:\nUser: earlier question" in prompt
    assert chunk.text in prompt

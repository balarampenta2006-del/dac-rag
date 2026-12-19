"""Tests for the persistent FAISS + SQLite vector store."""
from __future__ import annotations

import numpy as np
import pytest

from conftest import DIM
from rag.store import VectorStore


def _basis(index: int, dim: int = DIM) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    vec[index] = 1.0
    return vec


def _piece(text: str, chunk_idx: int = 0, page=None, section=None) -> dict:
    return {"chunk_idx": chunk_idx, "page": page, "section": section, "text": text}


def test_add_search_persist_and_auto_rebuild(make_settings):
    s = make_settings()
    store = VectorStore(s.index_dir, s.embed_dim, "fake-embed")
    e1, e2 = _basis(0), _basis(1)
    pieces = [_piece("alpha cats purr"), _piece("beta cars drive", 1, page=3, section="Cars")]
    doc_id = store.add_document(
        "a.md", "sha-a", pieces, np.vstack([e1, e2]), ingest_sig="sig-a", chunker="recursive"
    )
    assert isinstance(doc_id, int)

    stats = store.stats()
    assert stats == {
        "documents": 1, "chunks": 2, "vectors": 2, "dim": s.embed_dim, "embed_model": "fake-embed",
    }

    results = store.search(e1, 5)
    assert len(results) == 2
    assert results[0][1] == pytest.approx(1.0)
    top = store.get_chunks([results[0][0]])[results[0][0]]
    assert top.text == "alpha cats purr" and top.page is None and top.section is None
    assert top.doc_name == "a.md" and top.chunk_idx == 0
    second = store.get_chunks([results[1][0]])[results[1][0]]
    assert second.page == 3 and second.section == "Cars" and second.chunk_idx == 1

    doc = store.get_document("a.md")
    assert doc["sha256"] == "sha-a" and doc["ingest_sig"] == "sig-a"
    assert doc["chunker"] == "recursive" and doc["n_chunks"] == 2
    assert [d["name"] for d in store.list_documents()] == ["a.md"]
    assert store.get_document("missing.md") is None
    assert store.get_chunks([]) == {} and store.get_vectors([]) == {}

    # A brand-new store object reads the same data from disk.
    store2 = VectorStore(s.index_dir, s.embed_dim, "fake-embed")
    assert store2.stats() == stats and store2.index.ntotal == 2
    store2.close()

    # Lost FAISS file -> rebuilt automatically from SQLite vectors.
    store.index_path.unlink()
    store3 = VectorStore(s.index_dir, s.embed_dim, "fake-embed")
    assert store3.index.ntotal == 2
    assert store3.get_chunks([store3.search(e1, 5)[0][0]])[store3.search(e1, 5)[0][0]].text == "alpha cats purr"
    store3.close()

    # Corrupted FAISS file -> rebuilt too.
    store.index_path.write_bytes(b"this is not a faiss index")
    store.reload()
    assert store.index.ntotal == 2
    assert len(store.search(e2, 5)) == 2

    # Another connection adds a document; reload() picks it up.
    other = VectorStore(s.index_dir, s.embed_dim, "fake-embed")
    e3 = _basis(2)
    other.add_document("b.md", "sha-b", [_piece("gamma rays shine")], e3[None, :])
    store.reload()
    assert store.stats()["chunks"] == 3 and store.index.ntotal == 3
    res = store.search(e3, 1)[0]
    assert store.get_chunks([res[0]])[res[0]].text == "gamma rays shine"
    other.close()
    store.close()


def test_replace_delete_and_clear(make_settings):
    s = make_settings()
    store = VectorStore(s.index_dir, s.embed_dim, "fake-embed")
    emb = _basis(0)[None, :]

    store.add_document("a.md", "sha-1", [_piece("old text")], emb)
    store.add_document("a.md", "sha-2", [_piece("new text")], emb)
    stats = store.stats()
    assert stats["documents"] == 1 and stats["chunks"] == 1 and stats["vectors"] == 1
    top_id = store.search(emb[0], 1)[0][0]
    assert store.get_chunks([top_id])[top_id].text == "new text"
    assert store.get_document("a.md")["sha256"] == "sha-2"

    store.add_document("b.md", "sha-3", [_piece("b text")], emb)
    assert store.stats()["documents"] == 2 and store.index.ntotal == 2
    assert store.delete_document("a.md") is True
    assert store.delete_document("a.md") is False
    assert store.delete_document("nope.md") is False
    stats = store.stats()
    assert stats["documents"] == 1 and stats["chunks"] == 1 and stats["vectors"] == 1
    assert [d["name"] for d in store.list_documents()] == ["b.md"]

    assert store.clear() == 1
    assert store.stats()["documents"] == 0 and store.stats()["chunks"] == 0 and store.stats()["vectors"] == 0
    assert store.list_documents() == [] and store.search(emb[0], 3) == []
    # Store remains usable after clear.
    store.add_document("c.md", "sha-4", [_piece("c text")], emb)
    assert store.stats()["chunks"] == 1 and store.index.ntotal == 1
    store.close()


def test_add_document_validation(make_settings):
    s = make_settings()
    store = VectorStore(s.index_dir, s.embed_dim, "fake-embed")
    with pytest.raises(ValueError, match="no chunks"):
        store.add_document("empty.md", "sha", [], np.zeros((0, s.embed_dim), dtype=np.float32))
    with pytest.raises(ValueError, match="Expected embeddings"):
        store.add_document("x.md", "sha", [_piece("x")], np.zeros((2, s.embed_dim), dtype=np.float32))
    with pytest.raises(ValueError, match="Expected embeddings"):
        store.add_document("x.md", "sha", [_piece("x")], np.zeros((1, s.embed_dim + 3), dtype=np.float32))
    with pytest.raises(ValueError, match="Query vector"):
        store.search(np.zeros(s.embed_dim + 1, dtype=np.float32), 1)
    assert store.stats()["documents"] == 0
    store.close()


def test_dim_and_embed_model_guards(make_settings, tmp_path):
    s = make_settings()
    store = VectorStore(s.index_dir, s.embed_dim, "fake-embed")
    store.add_document("a.md", "sha", [_piece("alpha")], _basis(0)[None, :])
    store.close()

    with pytest.raises(ValueError, match="EMBED_DIM"):
        VectorStore(s.index_dir, s.embed_dim + 1, "fake-embed")
    with pytest.raises(ValueError, match="embedding model"):
        VectorStore(s.index_dir, s.embed_dim, "other-model")

    # An index that becomes empty may switch embedding model / dimension without manual cleanup.
    empty_dir = tmp_path / "empty-index"
    st = VectorStore(empty_dir, s.embed_dim, "model-a")
    st.add_document("a.md", "sha", [_piece("alpha")], _basis(0)[None, :])
    assert st.delete_document("a.md") is True
    st.close()

    st2 = VectorStore(empty_dir, s.embed_dim, "model-b")
    assert st2.stats()["chunks"] == 0 and st2.stats()["embed_model"] == "model-b"
    st2.add_document("a.md", "sha", [_piece("alpha")], _basis(0)[None, :])
    st2.close()

    st3 = VectorStore(empty_dir, s.embed_dim, "model-b")
    assert st3.stats()["chunks"] == 1
    st3.close()

    # Brand-new empty directory accepts a different dimension immediately.
    st4 = VectorStore(tmp_path / "new-dim", 8, "model-a")
    assert st4.stats()["dim"] == 8 and st4.stats()["vectors"] == 0
    st4.close()


def test_store_context_manager_and_atomic_replace(make_settings):
    s = make_settings()
    emb = _basis(0)[None, :]
    with VectorStore(s.index_dir, s.embed_dim, "fake-embed") as store:
        store.add_document("doc.md", "sha-1", [_piece("original")], emb)
        # Replacing with invalid data must not delete the existing document.
        with pytest.raises(ValueError):
            store.add_document("doc.md", "sha-2", [_piece("bad")], np.zeros((2, s.embed_dim), dtype=np.float32))
        assert store.stats()["documents"] == 1
        assert store.get_document("doc.md")["sha256"] == "sha-1"

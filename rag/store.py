"""Persistent vector store.

* SQLite  (chunks.db)   -> source of truth: documents, chunk text, metadata AND raw embeddings
* FAISS   (faiss.index) -> fast vector search structure, saved to disk after every change

Because embeddings are also kept in SQLite, the FAISS index can always be rebuilt
automatically if the index file is missing, corrupted, or out of sync.
"""
from __future__ import annotations

import os
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import faiss
import numpy as np


@dataclass
class Chunk:
    id: int
    doc_id: int
    doc_name: str
    chunk_idx: int
    page: Optional[int]
    text: str
    section: Optional[str] = None


class VectorStore:
    def __init__(self, index_dir: Path, dim: int, embed_model: Optional[str] = None):
        self.dir = Path(index_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.dim = int(dim)
        self.embed_model = embed_model
        self.index_path = self.dir / "faiss.index"
        self.lock = threading.RLock()
        self.conn = sqlite3.connect(self.dir / "chunks.db", check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        try:
            self._init_db()
            self.index = self._load_or_rebuild()
        except Exception:
            self.conn.close()
            raise

    def close(self) -> None:
        with self.lock:
            self.conn.close()

    def __enter__(self) -> "VectorStore":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    # ------------------------------------------------------------------ setup
    def _columns(self, table: str) -> set[str]:
        return {row["name"] for row in self.conn.execute(f"PRAGMA table_info({table})")}

    def _init_db(self) -> None:
        with self.lock:
            self.conn.executescript(
                """
                PRAGMA foreign_keys = ON;
                PRAGMA journal_mode = WAL;
                CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
                CREATE TABLE IF NOT EXISTS documents(
                    doc_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT UNIQUE NOT NULL,
                    sha256 TEXT NOT NULL,
                    n_chunks INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    ingest_sig TEXT NOT NULL DEFAULT '',
                    chunker TEXT NOT NULL DEFAULT ''
                );
                CREATE TABLE IF NOT EXISTS chunks(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_id INTEGER NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                    chunk_idx INTEGER NOT NULL,
                    page INTEGER,
                    section TEXT,
                    text TEXT NOT NULL,
                    embedding BLOB NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
                """
            )
            # Lightweight migration for indexes created by earlier versions.
            if "section" not in self._columns("chunks"):
                self.conn.execute("ALTER TABLE chunks ADD COLUMN section TEXT")
            if "ingest_sig" not in self._columns("documents"):
                self.conn.execute("ALTER TABLE documents ADD COLUMN ingest_sig TEXT NOT NULL DEFAULT ''")
            if "chunker" not in self._columns("documents"):
                self.conn.execute("ALTER TABLE documents ADD COLUMN chunker TEXT NOT NULL DEFAULT ''")
            self.conn.commit()

            self._ensure_meta("dim", self.dim)
            if self.embed_model is not None:
                self._ensure_meta("embed_model", self.embed_model)
            else:
                row = self.conn.execute("SELECT value FROM meta WHERE key='embed_model'").fetchone()
                self.embed_model = row["value"] if row else ""

    def _ensure_meta(self, key: str, value) -> None:
        """Store meta[key]=value; on mismatch raise only if the index already holds documents."""
        value = str(value)
        row = self.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        if row is None or not row["value"]:
            self.conn.execute(
                "INSERT INTO meta(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, value),
            )
            self.conn.commit()
            return
        old = str(row["value"])
        if old == value:
            return
        has_docs = self.conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0] > 0
        if not has_docs:
            self.conn.execute("UPDATE meta SET value=? WHERE key=?", (value, key))
            self.conn.commit()
            return
        if key == "dim":
            raise ValueError(
                f"Existing index was built with EMBED_DIM={old} but the current setting is {value}. "
                f"Set EMBED_DIM={old} or delete the '{self.dir}' folder and re-ingest."
            )
        raise ValueError(
            f"Existing index was built with embedding model '{old}' but the current setting is "
            f"'{value}'. Set GEMINI_EMBED_MODEL={old} or delete the '{self.dir}' folder and re-ingest."
        )

    def _new_index(self) -> faiss.Index:
        # Inner product on L2-normalised vectors == cosine similarity.
        # IDMap2 lets us use SQLite chunk ids as FAISS ids and remove vectors by id.
        return faiss.IndexIDMap2(faiss.IndexFlatIP(self.dim))

    def _count(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]

    def _load_or_rebuild(self) -> faiss.Index:
        if self.index_path.exists():
            try:
                idx = faiss.read_index(str(self.index_path))
                if idx.d == self.dim and idx.ntotal == self._count():
                    return idx
            except Exception:
                pass  # unreadable index -> rebuild below
        return self.rebuild_index()

    def rebuild_index(self) -> faiss.Index:
        with self.lock:
            idx = self._new_index()
            rows = self.conn.execute("SELECT id, embedding FROM chunks ORDER BY id").fetchall()
            if rows:
                ids = np.asarray([row["id"] for row in rows], dtype=np.int64)
                vecs = np.vstack([np.frombuffer(row["embedding"], dtype=np.float32) for row in rows])
                idx.add_with_ids(np.ascontiguousarray(vecs, dtype=np.float32), ids)
            self.index = idx
            self._save()
            return idx

    def _save(self) -> None:
        tmp = self.index_path.with_suffix(".tmp")
        faiss.write_index(self.index, str(tmp))
        os.replace(tmp, self.index_path)  # atomic swap -> never a half-written index

    def reload(self) -> None:
        """Re-sync from disk (e.g. after ingesting via CLI in another process)."""
        with self.lock:
            self.index = self._load_or_rebuild()

    # ------------------------------------------------------------------ writes
    def add_document(
        self,
        name: str,
        sha256: str,
        pieces: list[dict],
        embeddings: np.ndarray,
        ingest_sig: str = "",
        chunker: str = "",
    ) -> int:
        """Add a document, replacing any existing document with the same name.

        pieces: [{'text', 'page', 'section', 'chunk_idx'}]
        """
        if not pieces:
            raise ValueError("Cannot add a document with no chunks")
        embeddings = np.asarray(embeddings, dtype=np.float32)
        if embeddings.shape != (len(pieces), self.dim):
            raise ValueError(
                f"Expected embeddings of shape {(len(pieces), self.dim)}, got {embeddings.shape}"
            )
        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        with self.lock:
            old_ids: list[int] = []
            try:
                cur = self.conn.cursor()
                existing = cur.execute("SELECT doc_id FROM documents WHERE name=?", (name,)).fetchone()
                if existing is not None:
                    old_ids = [
                        r[0]
                        for r in cur.execute("SELECT id FROM chunks WHERE doc_id=?", (existing["doc_id"],))
                    ]
                    cur.execute("DELETE FROM documents WHERE doc_id=?", (existing["doc_id"],))

                cur.execute(
                    "INSERT INTO documents(name, sha256, n_chunks, created_at, ingest_sig, chunker) "
                    "VALUES(?,?,?,?,?,?)",
                    (
                        name,
                        sha256,
                        len(pieces),
                        datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        ingest_sig,
                        chunker,
                    ),
                )
                doc_id = int(cur.lastrowid)
                ids: list[int] = []
                for piece, emb in zip(pieces, embeddings):
                    cur.execute(
                        "INSERT INTO chunks(doc_id, chunk_idx, page, section, text, embedding) "
                        "VALUES(?,?,?,?,?,?)",
                        (
                            doc_id,
                            piece["chunk_idx"],
                            piece.get("page"),
                            piece.get("section"),
                            piece["text"],
                            emb.tobytes(),
                        ),
                    )
                    ids.append(int(cur.lastrowid))
                self.conn.commit()
            except Exception:
                self.conn.rollback()
                raise

            try:
                if old_ids:
                    self.index.remove_ids(np.asarray(old_ids, dtype=np.int64))
                self.index.add_with_ids(embeddings, np.asarray(ids, dtype=np.int64))
                self._save()
            except Exception:
                self.rebuild_index()
                raise
            return doc_id

    def delete_document(self, name: str) -> bool:
        with self.lock:
            row = self.conn.execute("SELECT doc_id FROM documents WHERE name=?", (name,)).fetchone()
            if row is None:
                return False
            ids = [
                r[0] for r in self.conn.execute("SELECT id FROM chunks WHERE doc_id=?", (row["doc_id"],))
            ]
            if ids:
                self.index.remove_ids(np.asarray(ids, dtype=np.int64))
            self.conn.execute("DELETE FROM documents WHERE doc_id=?", (row["doc_id"],))
            self.conn.commit()
            self._save()
            return True

    def clear(self) -> int:
        """Remove every document and chunk. Returns the number of documents removed."""
        with self.lock:
            n_docs = int(self.conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
            self.conn.execute("DELETE FROM chunks")
            self.conn.execute("DELETE FROM documents")
            self.conn.commit()
            self.index = self._new_index()
            self._save()
            return n_docs

    # ------------------------------------------------------------------ reads
    def search(self, qvec: np.ndarray, k: int) -> list[tuple[int, float]]:
        with self.lock:
            vector = np.asarray(qvec, dtype=np.float32).reshape(1, -1)
            if vector.shape[1] != self.dim:
                raise ValueError(f"Query vector has dimension {vector.shape[1]}, expected {self.dim}")
            if self.index.ntotal == 0 or k <= 0:
                return []
            scores, ids = self.index.search(np.ascontiguousarray(vector), min(k, self.index.ntotal))
            return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]

    def get_chunks(self, ids: list[int]) -> dict[int, Chunk]:
        if not ids:
            return {}
        with self.lock:
            placeholders = ",".join("?" * len(ids))
            rows = self.conn.execute(
                f"""SELECT c.id, c.doc_id, d.name, c.chunk_idx, c.page, c.section, c.text
                    FROM chunks c JOIN documents d ON d.doc_id = c.doc_id
                    WHERE c.id IN ({placeholders})""",
                ids,
            ).fetchall()
        return {
            r["id"]: Chunk(
                r["id"], r["doc_id"], r["name"], r["chunk_idx"], r["page"], r["text"], r["section"]
            )
            for r in rows
        }

    def get_vectors(self, ids: list[int]) -> dict[int, np.ndarray]:
        """Raw vectors for the given chunk ids (used by MMR)."""
        if not ids:
            return {}
        with self.lock:
            placeholders = ",".join("?" * len(ids))
            rows = self.conn.execute(
                f"SELECT id, embedding FROM chunks WHERE id IN ({placeholders})", ids
            ).fetchall()
        return {
            int(r["id"]): np.frombuffer(r["embedding"], dtype=np.float32).astype(np.float32, copy=True)
            for r in rows
        }

    def all_texts(self) -> list[tuple[int, str]]:
        with self.lock:
            return [(r["id"], r["text"]) for r in self.conn.execute("SELECT id, text FROM chunks ORDER BY id")]

    def signature(self) -> tuple[int, int]:
        """Cheap fingerprint of corpus state; used to invalidate the BM25 index."""
        with self.lock:
            r = self.conn.execute("SELECT COUNT(*), COALESCE(MAX(id), 0) FROM chunks").fetchone()
            return int(r[0]), int(r[1])

    def get_document(self, name: str) -> Optional[dict]:
        with self.lock:
            r = self.conn.execute("SELECT * FROM documents WHERE name=?", (name,)).fetchone()
            return dict(r) if r else None

    def list_documents(self) -> list[dict]:
        with self.lock:
            return [dict(r) for r in self.conn.execute("SELECT * FROM documents ORDER BY created_at DESC, doc_id DESC")]

    def stats(self) -> dict:
        with self.lock:
            n_docs = self.conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            n_chunks = self._count()
            return {
                "documents": int(n_docs),
                "chunks": int(n_chunks),
                "vectors": int(self.index.ntotal),
                "dim": self.dim,
                "embed_model": self.embed_model or "",
            }

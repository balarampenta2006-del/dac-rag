"""Retrieval strategies: dense (Gemini embeddings + FAISS), sparse (BM25) and their hybrids.

Modes
-----
* ``dense``  - cosine similarity search over FAISS vectors.
* ``bm25``   - keyword search; strong for IDs, codes and exact terms.
* ``hybrid`` - dense + BM25 fused with RRF or weighted min-max scores (alpha = dense weight).
* ``mmr``    - dense candidates re-ranked for both relevance and diversity.
"""
from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from typing import Optional

import numpy as np
from rank_bm25 import BM25Okapi

from .config import Settings
from .store import Chunk, VectorStore

RETRIEVAL_MODES = ("hybrid", "dense", "bm25", "mmr")
FUSION_METHODS = ("rrf", "weighted")

_TOKEN = re.compile(r"\w+", re.UNICODE)
_STOP = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with", "is", "are", "was", "were",
    "be", "been", "it", "this", "that", "these", "those", "as", "at", "by", "from", "what", "which",
    "who", "how", "do", "does", "did", "i", "you", "we", "they", "he", "she",
}


def tokenize(text: str) -> list[str]:
    return [token for token in _TOKEN.findall(text.lower()) if token not in _STOP]


@dataclass
class Hit:
    chunk: Chunk
    score: float
    dense_score: Optional[float] = None
    dense_rank: Optional[int] = None
    bm25_score: Optional[float] = None
    bm25_rank: Optional[int] = None

    def to_dict(self, idx: int) -> dict:
        """Serialisable form used by the UI (n is the 1-based citation number)."""
        return {
            "n": idx,
            "source": self.chunk.doc_name,
            "page": self.chunk.page,
            "section": self.chunk.section,
            "text": self.chunk.text,
            "score": round(float(self.score), 4),
            "dense_score": None if self.dense_score is None else round(float(self.dense_score), 4),
            "bm25_score": None if self.bm25_score is None else round(float(self.bm25_score), 4),
            "dense_rank": self.dense_rank,
            "bm25_rank": self.bm25_rank,
        }


class HybridRetriever:
    def __init__(self, store: VectorStore, client, settings: Settings):
        self.store, self.client, self.s = store, client, settings
        self._bm25: Optional[BM25Okapi] = None
        self._bm25_ids: list[int] = []
        self._sig: Optional[tuple[int, int]] = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ BM25 lifecycle
    def _ensure_bm25(self) -> None:
        with self._lock:
            sig = self.store.signature()
            if sig == self._sig:
                return
            rows = self.store.all_texts()
            self._bm25_ids = [row[0] for row in rows]
            self._bm25 = BM25Okapi([tokenize(text) or ["_"] for _, text in rows]) if rows else None
            self._sig = sig

    def _sparse(self, query: str, k: int) -> list[tuple[int, float]]:
        self._ensure_bm25()
        tokens = tokenize(query)
        if self._bm25 is None or not tokens or k <= 0:
            return []
        scores = self._bm25.get_scores(tokens)
        order = np.argsort(-scores, kind="stable")[:k]
        return [(self._bm25_ids[i], float(scores[i])) for i in order if scores[i] > 0]

    # ------------------------------------------------------------------ dense / MMR
    def _dense(self, query: str, k: int) -> list[tuple[int, float]]:
        if self.store.index.ntotal == 0 or k <= 0:
            return []
        qvec = self.client.embed([query], "RETRIEVAL_QUERY")[0]
        return self.store.search(qvec, k)

    def _mmr(self, query: str, top_k: int, fetch_k: int, lam: float) -> list[tuple[int, float]]:
        """Maximal Marginal Relevance: relevance to the query minus redundancy to picks so far."""
        candidates = self._dense(query, fetch_k)
        if len(candidates) <= top_k:
            return candidates

        vectors = self.store.get_vectors([cid for cid, _ in candidates])
        candidates = [(cid, score) for cid, score in candidates if cid in vectors]
        similarities = dict(candidates)
        selected: list[int] = []
        remaining = [cid for cid, _ in candidates]

        while remaining and len(selected) < top_k:
            best_id: Optional[int] = None
            best_value: Optional[float] = None
            for cid in remaining:
                redundancy = max(
                    (float(np.dot(vectors[cid], vectors[other])) for other in selected),
                    default=0.0,
                )
                value = lam * similarities[cid] - (1.0 - lam) * redundancy
                if best_value is None or value > best_value:
                    best_id, best_value = cid, value
            selected.append(best_id)  # type: ignore[arg-type]
            remaining.remove(best_id)  # type: ignore[arg-type]

        return [(cid, similarities[cid]) for cid in selected]

    # ------------------------------------------------------------------ public
    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        alpha: Optional[float] = None,
        fusion: Optional[str] = None,
        mode: Optional[str] = None,
        mmr_lambda: Optional[float] = None,
    ) -> list[Hit]:
        top_k = self.s.top_k if top_k is None else int(top_k)
        mode = (mode or self.s.mode or "hybrid").lower()
        if top_k <= 0 or not query or not query.strip():
            return []
        if mode not in RETRIEVAL_MODES:
            raise ValueError(f"Unknown retrieval mode '{mode}'. Choose from: {', '.join(RETRIEVAL_MODES)}")

        if mode == "dense":
            return self._dense_hits(self._dense(query, top_k))
        if mode == "bm25":
            return self._sparse_hits(self._sparse(query, top_k))
        if mode == "mmr":
            lam = self.s.mmr_lambda if mmr_lambda is None else float(mmr_lambda)
            if not 0.0 <= lam <= 1.0:
                raise ValueError("mmr_lambda must be between 0 and 1")
            fetch_k = max(top_k * max(1, self.s.candidate_multiplier), 20)
            return self._dense_hits(self._mmr(query, top_k, fetch_k, lam))

        # ---- hybrid
        alpha = self.s.alpha if alpha is None else float(alpha)
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0 and 1")
        fusion = (fusion or self.s.fusion).lower()
        if fusion not in FUSION_METHODS:
            raise ValueError(f"Unknown fusion method '{fusion}'. Choose from: {', '.join(FUSION_METHODS)}")

        fetch_k = max(top_k * max(1, self.s.candidate_multiplier), 20)
        dense = self._dense(query, fetch_k) if alpha > 0 else []
        sparse = self._sparse(query, fetch_k) if alpha < 1 else []

        d_rank = {cid: rank for rank, (cid, _) in enumerate(dense, 1)}
        s_rank = {cid: rank for rank, (cid, _) in enumerate(sparse, 1)}
        d_score, s_score = dict(dense), dict(sparse)
        candidates = set(d_rank) | set(s_rank)

        fused: dict[int, float] = {}
        if fusion == "weighted":
            def norm(scores: dict[int, float]) -> dict[int, float]:
                if not scores:
                    return {}
                lo, hi = min(scores.values()), max(scores.values())
                return {cid: (val - lo) / (hi - lo) if hi > lo else 1.0 for cid, val in scores.items()}

            dense_norm, sparse_norm = norm(d_score), norm(s_score)
            for cid in candidates:
                fused[cid] = alpha * dense_norm.get(cid, 0.0) + (1.0 - alpha) * sparse_norm.get(cid, 0.0)
        else:  # Reciprocal Rank Fusion
            k_rrf = self.s.rrf_k
            for cid in candidates:
                fused[cid] = (
                    alpha * (1.0 / (k_rrf + d_rank[cid]) if cid in d_rank else 0.0)
                    + (1.0 - alpha) * (1.0 / (k_rrf + s_rank[cid]) if cid in s_rank else 0.0)
                )

        def sort_key(item: tuple[int, float]):
            cid, score = item
            ranks = [rank for rank in (d_rank.get(cid), s_rank.get(cid)) if rank is not None]
            return (-score, min(ranks) if ranks else 10**9, cid)

        top = sorted(fused.items(), key=sort_key)[:top_k]
        chunks = self.store.get_chunks([cid for cid, _ in top])
        return [
            Hit(
                chunk=chunks[cid],
                score=score,
                dense_score=d_score.get(cid),
                dense_rank=d_rank.get(cid),
                bm25_score=s_score.get(cid),
                bm25_rank=s_rank.get(cid),
            )
            for cid, score in top
            if cid in chunks
        ]

    # ------------------------------------------------------------------ single-signal helpers
    def _dense_hits(self, dense: list[tuple[int, float]]) -> list[Hit]:
        chunks = self.store.get_chunks([cid for cid, _ in dense])
        return [
            Hit(
                chunk=chunks[cid],
                score=score,
                dense_score=score,
                dense_rank=rank,
            )
            for rank, (cid, score) in enumerate(dense, 1)
            if cid in chunks
        ]

    def _sparse_hits(self, sparse: list[tuple[int, float]]) -> list[Hit]:
        chunks = self.store.get_chunks([cid for cid, _ in sparse])
        return [
            Hit(
                chunk=chunks[cid],
                score=score,
                bm25_score=score,
                bm25_rank=rank,
            )
            for rank, (cid, score) in enumerate(sparse, 1)
            if cid in chunks
        ]

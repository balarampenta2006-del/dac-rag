#!/usr/bin/env python
"""CLI question answering.

Examples:
    python query.py "How does hybrid retrieval work?"
    python query.py "What is policy POL-114?" --top-k 5 --mode hybrid --alpha 0.5
    python query.py "error E-4021" --mode bm25 --retrieve-only    # keyword search, no generation
    python query.py "home office stipend" --mode mmr --mmr-lambda 0.4
    python query.py "home office stipend" --mode hybrid --fusion weighted --alpha 0.3
"""
from __future__ import annotations

import argparse
import sys

from rag.config import Settings
from rag.errors import friendly_error
from rag.gemini_client import GeminiClient
from rag.pipeline import RAGPipeline
from rag.retrieval import FUSION_METHODS, RETRIEVAL_MODES
from rag.store import VectorStore


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question", help="Question to ask")
    ap.add_argument("--top-k", type=int, default=None, help="Number of chunks to retrieve (default 5)")
    ap.add_argument("--mode", choices=RETRIEVAL_MODES, default=None, help="Retrieval mode (default hybrid)")
    ap.add_argument("--alpha", type=float, default=None, help="Hybrid dense weight: 1=dense only, 0=BM25 only")
    ap.add_argument("--fusion", choices=FUSION_METHODS, default=None, help="Hybrid fusion method (rrf | weighted)")
    ap.add_argument("--mmr-lambda", type=float, default=None, help="MMR relevance vs diversity (1=relevance)")
    ap.add_argument("--retrieve-only", action="store_true", help="Skip generation (saves quota)")
    args = ap.parse_args()

    s = Settings.from_env()
    try:
        store = VectorStore(s.index_dir, s.embed_dim, s.embed_model)
    except ValueError as exc:
        print(f"Configuration error: {exc}")
        return 2
    if store.stats()["chunks"] == 0:
        print("Index is empty. Ingest documents first, e.g.: python ingest.py data/sample")
        return 1
    try:
        # Keyword-only retrieval needs neither embeddings nor generation, so skip the key check.
        keyword_only = args.retrieve_only and (args.mode or s.mode) == "bm25"
        client = None if keyword_only else GeminiClient(s)
        rag = RAGPipeline(store, client, s)
        hits = rag.retrieve(
            args.question,
            top_k=args.top_k,
            mode=args.mode,
            alpha=args.alpha,
            fusion=args.fusion,
            mmr_lambda=args.mmr_lambda,
        )
    except ValueError as exc:
        print(f"Configuration error: {exc}")
        return 2
    except Exception as exc:  # noqa: BLE001 - network/API failure while embedding the query
        print(f"Request failed: {friendly_error(exc)}")
        return 1

    if not args.retrieve_only:
        print("\n--- Answer ---")
        try:
            for piece in rag.stream_answer(args.question, hits):
                print(piece, end="", flush=True)
        except Exception as exc:  # noqa: BLE001 - network/API failure while generating
            print(f"\nGeneration failed: {friendly_error(exc)}")
            return 1
        print()

    print("\n--- Sources ---")
    if not hits:
        print("(no matching chunks)")
        return 0
    for i, hit in enumerate(hits, 1):
        chunk = hit.chunk
        location = []
        if chunk.page:
            location.append(f"p.{chunk.page}")
        if chunk.section:
            location.append(chunk.section)
        location_text = f" ({' · '.join(location)})" if location else ""
        ranks = []
        if hit.dense_rank:
            ranks.append(f"dense#{hit.dense_rank}")
        if hit.bm25_rank:
            ranks.append(f"bm25#{hit.bm25_rank}")
        ranks_text = f"  {'  '.join(ranks)}" if ranks else ""
        print(f"[{i}] {chunk.doc_name}{location_text}  score={hit.score:.4f}{ranks_text}")
        print(f"    {chunk.text[:220].replace(chr(10), ' ')}...")
    return 0


if __name__ == "__main__":
    sys.exit(main())

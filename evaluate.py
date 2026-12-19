#!/usr/bin/env python
"""Retrieval benchmark over the persisted index: hit@k and MRR for each retrieval mode.

A "hit" means an expected substring appears in at least one of the top-k retrieved chunks.
This evaluates RETRIEVAL only (the most common failure point). Edit data/golden.json to match
your own documents. Dense/hybrid/MMR modes make one embedding call per question; bm25 is free.

Examples:
    python evaluate.py
    python evaluate.py --modes bm25 hybrid --k 4
    python evaluate.py --fusion weighted --alpha 0.6 --verbose
"""
from __future__ import annotations

import argparse
import sys

from rag.config import Settings
from rag.errors import friendly_error
from rag.evaluation import evaluate_retrieval, load_golden
from rag.gemini_client import GeminiClient
from rag.retrieval import FUSION_METHODS, RETRIEVAL_MODES, HybridRetriever
from rag.store import VectorStore


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--golden", default=None, help="Path to golden JSON (default: <DATA_DIR>/golden.json)")
    ap.add_argument("-k", type=int, default=4, help="Number of chunks to retrieve per question")
    ap.add_argument("--modes", nargs="+", default=list(RETRIEVAL_MODES), choices=RETRIEVAL_MODES)
    ap.add_argument("--alpha", type=float, default=None, help="Hybrid dense weight (default from settings)")
    ap.add_argument("--fusion", choices=FUSION_METHODS, default=None, help="Hybrid fusion (default from settings)")
    ap.add_argument("--mmr-lambda", type=float, default=None, help="MMR relevance vs diversity")
    ap.add_argument("--verbose", action="store_true", help="List missed questions for each mode")
    args = ap.parse_args()

    s = Settings.from_env()
    golden_path = args.golden or s.golden_path
    try:
        golden = load_golden(golden_path)
    except FileNotFoundError:
        print(f"Golden file not found: {golden_path}")
        return 2
    except ValueError as exc:
        print(f"Invalid golden file: {exc}")
        return 2

    try:
        store = VectorStore(s.index_dir, s.embed_dim, s.embed_model)
    except ValueError as exc:
        print(f"Configuration error: {exc}")
        return 2
    if store.stats()["chunks"] == 0:
        print("Index is empty. Ingest documents first, e.g.: python ingest.py data/sample")
        return 1
    try:
        # Keyword-only evaluation never calls the embedding model, so no API key is needed.
        needs_embeddings = any(mode != "bm25" for mode in args.modes)
        client = GeminiClient(s) if needs_embeddings else None
        retriever = HybridRetriever(store, client, s)
        results = evaluate_retrieval(
            retriever,
            golden,
            k=args.k,
            modes=args.modes,
            alpha=args.alpha,
            fusion=args.fusion,
            mmr_lambda=args.mmr_lambda,
        )
    except ValueError as exc:
        print(f"Configuration error: {exc}")
        return 2
    except Exception as exc:  # noqa: BLE001 - network/API failure while benchmarking
        print(f"Request failed: {friendly_error(exc)}")
        return 1

    print(f"Golden set: {golden_path} ({len(golden)} questions, k={args.k})")
    if "hybrid" in args.modes:
        print(f"Hybrid settings: fusion={args.fusion or s.fusion}, alpha={s.alpha if args.alpha is None else args.alpha}")
    print()
    print(f"{'mode':<10}{'hits':<9}{'hit@k':<9}{'MRR'}")
    print("-" * 36)
    for result in results:
        print(
            f"{result.mode:<10}{result.hits}/{result.total:<7}{result.hit_rate:<9.3f}{result.mrr:.3f}"
        )
    if args.verbose:
        for result in results:
            if not result.misses:
                continue
            print(f"\nMisses for {result.mode}:")
            for miss in result.misses:
                print(f"  - {miss['question']}  (expected: {', '.join(miss['expected'])})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

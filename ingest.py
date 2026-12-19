#!/usr/bin/env python
"""CLI ingestion.

Examples:
    python ingest.py data/sample                 # ingest a folder (recursive)
    python ingest.py report.pdf notes.md         # ingest specific files
    python ingest.py --list                      # list indexed documents
    python ingest.py --delete report.pdf         # remove a document
    python ingest.py --clear                     # remove all documents
    python ingest.py data/sample --force         # re-ingest even if unchanged
    python ingest.py data/sample --chunker markdown --chunk-size 600
    python ingest.py data/sample --chunker semantic --percentile 85
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from rag.chunking import CHUNKER_NAMES, make_chunker
from rag.config import Settings
from rag.gemini_client import GeminiClient
from rag.loaders import SUPPORTED_EXTENSIONS
from rag.pipeline import IngestionPipeline
from rag.store import VectorStore


def _print_stats(store: VectorStore) -> None:
    stats = store.stats()
    print(
        f"Index: {stats['documents']} document(s), {stats['chunks']} chunk(s), "
        f"{stats['vectors']} vector(s), dim {stats['dim']}"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", help="Files or folders to ingest")
    ap.add_argument("--force", action="store_true", help="Re-ingest unchanged files")
    ap.add_argument("--list", action="store_true", help="List indexed documents")
    ap.add_argument("--delete", metavar="NAME", help="Delete a document by name")
    ap.add_argument("--clear", action="store_true", help="Delete ALL indexed documents")
    ap.add_argument("--chunker", choices=CHUNKER_NAMES, help="Chunking strategy (default: from .env or semantic)")
    ap.add_argument("--chunk-size", type=int, help="Chunk size in chars (recursive/markdown/fixed)")
    ap.add_argument("--chunk-overlap", type=int, help="Chunk overlap in chars (recursive/markdown/fixed)")
    ap.add_argument("--percentile", type=float, help="Semantic breakpoint percentile (default 90)")
    ap.add_argument("--min-chars", type=int, help="Semantic minimum chunk size in chars")
    ap.add_argument("--max-chars", type=int, help="Semantic maximum chunk size in chars")
    ap.add_argument("--overlap", type=int, help="Semantic overlap in sentences")
    args = ap.parse_args()

    s = Settings.from_env()
    overrides = {
        "chunker": args.chunker,
        "chunk_size": args.chunk_size,
        "chunk_overlap": args.chunk_overlap,
        "breakpoint_percentile": args.percentile,
        "min_chunk_chars": args.min_chars,
        "max_chunk_chars": args.max_chars,
        "overlap_sentences": args.overlap,
    }
    overrides = {key: value for key, value in overrides.items() if value is not None}
    if overrides:
        s = replace(s, **overrides)

    try:
        make_chunker(s, embed_fn=lambda texts: None)  # validate settings without embedding anything
        store = VectorStore(s.index_dir, s.embed_dim, s.embed_model)
    except ValueError as exc:
        print(f"Configuration error: {exc}")
        return 2

    if args.list:
        docs = store.list_documents()
        if not docs:
            print("No documents indexed.")
        for doc in docs:
            chunker = doc.get("chunker") or "-"
            print(f"{doc['name']:42s} {chunker:10s} {doc['n_chunks']:5d} chunks   {doc['created_at']}")
        _print_stats(store)
        return 0

    if args.delete:
        print("Deleted." if store.delete_document(args.delete) else "Not found.")
        return 0

    if args.clear:
        removed = store.clear()
        print(f"Cleared {removed} document(s).")
        _print_stats(store)
        return 0

    if not args.paths:
        ap.print_help()
        return 1

    files: list[Path] = []
    missing: list[str] = []
    for raw in args.paths:
        path = Path(raw)
        if path.is_dir():
            files += [
                f for f in sorted(path.rglob("*")) if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
            ]
        elif path.exists():
            files.append(path)
        else:
            missing.append(raw)
    for raw in missing:
        print(f"! not found: {raw}")
    if not files:
        print("No files to ingest.")
        return 1

    try:
        client = GeminiClient(s)
    except ValueError as exc:
        print(f"Configuration error: {exc}")
        return 2

    pipeline = IngestionPipeline(store, client, s)
    errors = 0
    for path in files:
        last = {"stage": ""}

        def progress(stage: str, frac: float, _last=last) -> None:
            if stage != _last["stage"]:
                _last["stage"] = stage
                print(f"   {min(max(frac, 0.0), 1.0) * 100:5.1f}%  {stage}", flush=True)

        print(f"-> {path}")
        try:
            result = pipeline.ingest_path(path, force=args.force, progress=progress)
            print(f"   {result.status}: {result.n_chunks} chunks")
        except Exception as exc:  # keep going on bad files
            errors += 1
            print(f"   ERROR: {exc}")

    _print_stats(store)
    return 1 if errors == len(files) else 0


if __name__ == "__main__":
    sys.exit(main())

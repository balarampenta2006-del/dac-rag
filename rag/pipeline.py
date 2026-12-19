"""High-level pipelines: ingestion (load -> chunk -> embed -> persist) and RAG question answering."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Optional

from .chunking import chunking_signature, make_chunker
from .config import Settings
from .loaders import load_file
from .retrieval import Hit, HybridRetriever
from .store import VectorStore

ProgressFn = Callable[[str, float], None]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass
class IngestResult:
    name: str
    status: str  # "ingested" | "skipped" | "empty"
    n_chunks: int = 0


# ============================================================================ ingestion
class IngestionPipeline:
    def __init__(self, store: VectorStore, client, settings: Settings):
        self.store, self.client, self.s = store, client, settings

    def ingest_path(
        self,
        path: str | Path,
        name: Optional[str] = None,
        force: bool = False,
        progress: Optional[ProgressFn] = None,
    ) -> IngestResult:
        progress = progress or (lambda stage, frac: None)
        path = Path(path)
        name = name or path.name
        digest = sha256_file(path)
        signature = chunking_signature(self.s)

        existing = self.store.get_document(name)
        if (
            existing
            and not force
            and existing["sha256"] == digest
            and existing.get("ingest_sig") == signature
        ):
            return IngestResult(name, "skipped", existing["n_chunks"])

        progress("Reading file", 0.02)
        segments = load_file(path)

        embed_fn = lambda texts: self.client.embed(texts, "SEMANTIC_SIMILARITY")  # noqa: E731
        chunker = make_chunker(self.s, embed_fn=embed_fn)

        pieces: list[dict] = []
        for i, seg in enumerate(segments):
            progress(
                f"Chunking ({i + 1}/{len(segments)})",
                0.05 + 0.55 * i / max(len(segments), 1),
            )
            for piece in chunker.split(seg.text):
                pieces.append({"text": piece.text, "page": seg.page, "section": piece.section})
        if not pieces:
            return IngestResult(name, "empty", 0)
        for i, piece in enumerate(pieces):
            piece["chunk_idx"] = i

        progress("Embedding chunks", 0.65)
        embeddings = self.client.embed(
            [piece["text"] for piece in pieces],
            "RETRIEVAL_DOCUMENT",
            progress=lambda done, total: progress("Embedding chunks", 0.65 + 0.3 * done / total),
        )

        progress("Saving to FAISS + SQLite", 0.97)
        self.store.add_document(
            name,
            digest,
            pieces,
            embeddings,
            ingest_sig=signature,
            chunker=(self.s.chunker or "").lower(),
        )
        progress("Done", 1.0)
        return IngestResult(name, "ingested", len(pieces))


# ============================================================================ question answering
SYSTEM_PROMPT = (
    "You are a precise assistant that answers questions using ONLY the provided context excerpts.\n"
    "- Cite the excerpts you use inline like [1], [2].\n"
    "- If the context does not contain the answer, say you could not find it in the documents; "
    "do not guess or use outside knowledge.\n"
    "- Be concise and well-structured. Use Markdown where it helps."
)


class RAGPipeline:
    def __init__(self, store: VectorStore, client, settings: Settings):
        self.store, self.client, self.s = store, client, settings
        self.retriever = HybridRetriever(store, client, settings)

    def condense_question(self, question: str, history: list[dict]) -> str:
        """Rewrite a follow-up into a standalone question (costs one extra LLM call)."""
        if not history:
            return question
        convo = "\n".join(
            f"{m['role'].capitalize()}: {m['content'][:600]}" for m in history[-6:]
        )
        prompt = (
            "Chat history:\n"
            f"{convo}\n\n"
            f"Follow-up question: {question}\n\n"
            "Standalone question:"
        )
        try:
            return self.client.generate(
                prompt,
                system=(
                    "Rewrite the follow-up question as a standalone search query using the chat "
                    "history for context. Return ONLY the rewritten question."
                ),
            ) or question
        except Exception:  # noqa: BLE001 - rewriting is best-effort; fall back to the raw question
            return question

    def retrieve(self, query: str, **kwargs) -> list[Hit]:
        return self.retriever.retrieve(query, **kwargs)

    @staticmethod
    def build_prompt(question: str, hits: list[Hit], history: Optional[list[dict]] = None) -> str:
        context = "\n\n".join(
            f"[{i}] Source: {hit.chunk.doc_name}{RAGPipeline._location(hit)}"
            f"\n{hit.chunk.text}"
            for i, hit in enumerate(hits, 1)
        )
        convo = ""
        if history:
            convo = "Recent conversation:\n" + "\n".join(
                f"{m['role'].capitalize()}: {m['content'][:500]}" for m in history[-4:]
            ) + "\n\n"
        return f"Context excerpts:\n{context}\n\n{convo}Question: {question}\n\nAnswer:"

    @staticmethod
    def _location(hit: Hit) -> str:
        details = []
        if hit.chunk.page:
            details.append(f"page {hit.chunk.page}")
        if hit.chunk.section:
            details.append(f"section: {hit.chunk.section}")
        return f" ({', '.join(details)})" if details else ""

    def stream_answer(
        self, question: str, hits: list[Hit], history: Optional[list[dict]] = None
    ) -> Iterator[str]:
        if not hits:
            yield "I couldn't find anything relevant in the indexed documents."
            return
        yield from self.client.generate_stream(
            self.build_prompt(question, hits, history), system=SYSTEM_PROMPT
        )

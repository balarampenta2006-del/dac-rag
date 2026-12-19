"""Chunking strategies.

Four strategies are provided, all returning a list of `Piece` objects:

* ``semantic``  - split where embedding similarity drops (topic shifts). Uses Gemini embeddings.
* ``recursive`` - paragraphs -> lines -> sentences -> words, with character overlap.
* ``markdown``  - split on Markdown headings and keep the heading path as section metadata.
* ``fixed``     - fixed-size sliding window (capped at a whitespace boundary when possible).

The semantic chunker follows this algorithm:
1. Split text into sentences.
2. Embed every sentence together with `buffer_size` neighbours on each side.
3. Compute the cosine distance between consecutive windows.
4. Place a breakpoint wherever the distance is above the `breakpoint_percentile` percentile.
5. Enforce size limits: merge tiny groups, split oversized ones.
6. Optionally prepend `overlap_sentences` sentences of the previous chunk for context.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

CHUNKER_NAMES = ("semantic", "recursive", "markdown", "fixed")

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_PARA_SPLIT = re.compile(r"\n\s*\n")
_HEADING = re.compile(r"^(#{1,3})\s+(.*\S)\s*$")

EmbedFn = Callable[[list[str]], np.ndarray]  # must return L2-normalised rows


@dataclass
class Piece:
    """One chunk of text plus optional structural metadata."""

    text: str
    section: Optional[str] = None


def _chars(sentences: list[str]) -> int:
    return sum(len(s) for s in sentences) + max(len(sentences) - 1, 0)


# ============================================================================ sentence helpers
def split_sentences(text: str, max_chars: int = 1800) -> list[str]:
    """Split into sentences, treating blank lines as hard paragraph boundaries."""
    sentences: list[str] = []
    for para in _PARA_SPLIT.split(text):
        para = re.sub(r"\s+", " ", para).strip()
        if not para:
            continue
        for sentence in _SENT_SPLIT.split(para):
            sentence = sentence.strip()
            if not sentence:
                continue
            while len(sentence) > max_chars:  # hard-split pathological sentences
                cut = sentence.rfind(" ", 0, max_chars)
                cut = cut if cut > 0 else max_chars
                if cut >= len(sentence):
                    break
                sentences.append(sentence[:cut].strip())
                sentence = sentence[cut:].strip()
            if sentence:
                sentences.append(sentence)
    return sentences


# ============================================================================ semantic chunker
class SemanticChunker:
    """Embedding-distance breakpoint chunker (see module docstring)."""

    def __init__(
        self,
        embed_fn: EmbedFn,
        *,
        breakpoint_percentile: float = 90.0,
        buffer_size: int = 1,
        min_chunk_chars: int = 300,
        max_chunk_chars: int = 1800,
        overlap_sentences: int = 1,
    ):
        if min_chunk_chars <= 0:
            raise ValueError("min_chunk_chars must be positive")
        if max_chunk_chars < min_chunk_chars:
            raise ValueError("max_chunk_chars must be >= min_chunk_chars")
        if not 0 < breakpoint_percentile <= 100:
            raise ValueError("breakpoint_percentile must be in (0, 100]")
        if buffer_size < 0:
            raise ValueError("buffer_size must be >= 0")
        if overlap_sentences < 0:
            raise ValueError("overlap_sentences must be >= 0")

        self.embed_fn = embed_fn
        self.percentile = breakpoint_percentile
        self.buffer = buffer_size
        self.min_chars = min_chunk_chars
        self.max_chars = max_chunk_chars
        self.overlap = overlap_sentences

    def split(self, text: str) -> list[Piece]:
        sentences = split_sentences(text, self.max_chars)
        if not sentences:
            return []
        if len(sentences) < 3:
            return [Piece(" ".join(sentences))]
        groups = self._semantic_groups(sentences)
        groups = self._enforce_sizes(groups)
        return [Piece(chunk) for chunk in self._render(groups)]

    # ------------------------------------------------------------------ internals
    def _semantic_groups(self, sentences: list[str]) -> list[list[str]]:
        n, b = len(sentences), self.buffer
        windows = [" ".join(sentences[max(0, i - b) : min(n, i + b + 1)]) for i in range(n)]
        emb = np.asarray(self.embed_fn(windows), dtype=np.float32)
        if emb.shape[0] != n:
            raise ValueError(f"embed_fn returned {emb.shape[0]} vectors for {n} sentences")
        distances = 1.0 - np.einsum("ij,ij->i", emb[:-1], emb[1:])
        threshold = np.percentile(distances, self.percentile)

        groups: list[list[str]] = []
        current = [sentences[0]]
        for i, distance in enumerate(distances):
            if distance > threshold:
                groups.append(current)
                current = []
            current.append(sentences[i + 1])
        groups.append(current)
        return groups

    def _enforce_sizes(self, groups: list[list[str]]) -> list[list[str]]:
        # 1) split oversized groups
        sized: list[list[str]] = []
        for group in groups:
            current: list[str] = []
            for sentence in group:
                if current and _chars(current + [sentence]) > self.max_chars:
                    sized.append(current)
                    current = []
                current.append(sentence)
            if current:
                sized.append(current)

        # 2) merge undersized groups into neighbours (without exceeding max)
        merged: list[list[str]] = []
        for group in sized:
            if (
                merged
                and _chars(merged[-1]) < self.min_chars
                and _chars(merged[-1] + group) <= self.max_chars
            ):
                merged[-1] = merged[-1] + group
            else:
                merged.append(group)
        if (
            len(merged) > 1
            and _chars(merged[-1]) < self.min_chars
            and _chars(merged[-2] + merged[-1]) <= self.max_chars
        ):
            merged[-2] = merged[-2] + merged.pop()
        return merged

    def _render(self, groups: list[list[str]]) -> list[str]:
        chunks: list[str] = []
        for i, group in enumerate(groups):
            prefix = groups[i - 1][-self.overlap :] if (i > 0 and self.overlap > 0) else []
            chunks.append(" ".join(prefix + group))
        return chunks


# ============================================================================ recursive chunker
def _validation(chunk_size: int, chunk_overlap: int) -> None:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")


class RecursiveChunker:
    """Split on the coarsest separator that works, then merge pieces up to `chunk_size`."""

    _SPLITTERS = (
        lambda text: re.findall(r".*?(?:\n[ \t]*\n+|\Z)", text, flags=re.S),       # paragraphs
        lambda text: re.findall(r".*?(?:\n+|\Z)", text, flags=re.S),               # lines
        lambda text: re.findall(r".*?(?:[.!?]+(?:\s+|\Z)|\Z)", text, flags=re.S),  # sentences
        lambda text: re.findall(r"\S+\s*", text),                                  # words
    )

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 120):
        _validation(chunk_size, chunk_overlap)
        self.chunk_size = chunk_size
        self.overlap = chunk_overlap

    def split(self, text: str) -> list[Piece]:
        text = text.strip()
        if not text:
            return []
        units = self._units(text, 0)
        return [Piece(chunk) for chunk in self._merge(units)]

    # ------------------------------------------------------------------ internals
    def _units(self, text: str, level: int) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text]
        if level >= len(self._SPLITTERS):  # pathological (e.g. one giant token): hard cut
            return [text[i : i + self.chunk_size] for i in range(0, len(text), self.chunk_size)]

        parts = [part for part in self._SPLITTERS[level](text) if part]
        if len(parts) <= 1:
            return self._units(text, level + 1)

        units: list[str] = []
        for part in parts:
            if len(part) > self.chunk_size:
                units.extend(self._units(part, level + 1))
            else:
                units.append(part)
        return units

    def _merge(self, units: list[str]) -> list[str]:
        chunks: list[str] = []
        current: list[str] = []

        for unit in units:
            if current and sum(map(len, current)) + len(unit) > self.chunk_size:
                chunks.append("".join(current))
                carry: list[str] = []
                carry_len = 0
                for previous in reversed(current):
                    if carry_len + len(previous) > self.overlap:
                        break
                    carry.append(previous)
                    carry_len += len(previous)
                carry.reverse()
                if carry_len + len(unit) > self.chunk_size:
                    carry = []
                current = carry
            current.append(unit)
        if current:
            chunks.append("".join(current))
        return [chunk.strip() for chunk in chunks if chunk.strip()]


# ============================================================================ markdown chunker
class MarkdownChunker:
    """Split on # / ## / ### headings; keep the heading path as `section` metadata."""

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 120):
        _validation(chunk_size, chunk_overlap)
        self.chunk_size = chunk_size
        self.splitter = RecursiveChunker(chunk_size, chunk_overlap)

    def split(self, text: str) -> list[Piece]:
        out: list[Piece] = []
        headers: dict[int, str] = {}
        section: Optional[str] = None
        buf: list[str] = []

        def flush() -> None:
            nonlocal buf
            lines = buf
            buf = []
            body = [line for line in lines if not _HEADING.match(line)]
            if not any(line.strip() for line in body):
                return  # heading-only sections carry no content
            content = "\n".join(lines).strip()
            if len(content) <= self.chunk_size:
                out.append(Piece(content, section))
            else:
                for piece in self.splitter.split(content):
                    out.append(Piece(piece.text, section))

        in_fence: Optional[str] = None
        for line in text.splitlines():
            stripped = line.lstrip()
            if in_fence is not None:
                if stripped.startswith(in_fence):
                    in_fence = None
                buf.append(line)
                continue
            if stripped.startswith("```") or stripped.startswith("~~~"):
                in_fence = stripped[:3]
                buf.append(line)
                continue
            match = _HEADING.match(line)
            if match:
                flush()
                level = len(match.group(1))
                headers = {lvl: title for lvl, title in headers.items() if lvl < level}
                headers[level] = match.group(2).strip()
                section = " > ".join(headers[lvl] for lvl in sorted(headers))
                buf = [line]
            else:
                buf.append(line)
        flush()
        return out


# ============================================================================ fixed chunker
class FixedChunker:
    """Fixed-size sliding window. Simple baseline; cuts may land on weak boundaries."""

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 120):
        _validation(chunk_size, chunk_overlap)
        self.chunk_size = chunk_size
        self.overlap = chunk_overlap

    def split(self, text: str) -> list[Piece]:
        text = text.strip()
        if not text:
            return []
        out: list[Piece] = []
        start, n = 0, len(text)
        while start < n:
            end = min(start + self.chunk_size, n)
            if end < n:
                floor = start + self.chunk_size // 2
                cut = text.rfind(" ", floor, end)
                if cut == -1:
                    cut = text.rfind("\n", floor, end)
                if cut > start:
                    end = cut
            piece = text[start:end].strip()
            if piece:
                out.append(Piece(piece))
            if end >= n:
                break
            next_start = max(end - self.overlap, start + 1)
            # Do not start the next window in the middle of a word.
            while 0 < next_start < n and text[next_start - 1].isalnum() and text[next_start].isalnum():
                next_start += 1
            if next_start >= n:
                break
            start = next_start
        return out


# ============================================================================ factory & signature
def make_chunker(settings, embed_fn: Optional[EmbedFn] = None):
    """Build the chunker selected in `settings`. `embed_fn` is required for semantic chunking."""
    name = (settings.chunker or "semantic").lower()
    if name == "semantic":
        if embed_fn is None:
            raise ValueError("Semantic chunking needs an embedding function")
        return SemanticChunker(
            embed_fn,
            breakpoint_percentile=settings.breakpoint_percentile,
            buffer_size=settings.buffer_size,
            min_chunk_chars=settings.min_chunk_chars,
            max_chunk_chars=settings.max_chunk_chars,
            overlap_sentences=settings.overlap_sentences,
        )
    if name == "recursive":
        return RecursiveChunker(settings.chunk_size, settings.chunk_overlap)
    if name == "markdown":
        return MarkdownChunker(settings.chunk_size, settings.chunk_overlap)
    if name == "fixed":
        return FixedChunker(settings.chunk_size, settings.chunk_overlap)
    raise ValueError(f"Unknown chunker '{settings.chunker}'. Choose from: {', '.join(CHUNKER_NAMES)}")


def chunking_signature(settings) -> str:
    """Fingerprint of the active chunking configuration.

    Only settings that affect the selected strategy are included, so irrelevant changes (or
    retrieval settings) never trigger unnecessary re-ingestion of unchanged files.
    """
    name = (settings.chunker or "semantic").lower()
    if name == "semantic":
        keys = (
            "chunker",
            "breakpoint_percentile",
            "buffer_size",
            "min_chunk_chars",
            "max_chunk_chars",
            "overlap_sentences",
        )
    else:
        keys = ("chunker", "chunk_size", "chunk_overlap")
    payload = {key: getattr(settings, key) for key in keys}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

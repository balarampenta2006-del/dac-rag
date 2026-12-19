"""Tests for chunking strategies (no network; semantic tests use the deterministic FakeClient)."""
from __future__ import annotations

import pytest

from conftest import FakeClient
from rag.chunking import (
    CHUNKER_NAMES,
    FixedChunker,
    MarkdownChunker,
    Piece,
    RecursiveChunker,
    SemanticChunker,
    chunking_signature,
    make_chunker,
    split_sentences,
)

CATS = " ".join(["Cats purr and meow. Kittens chase yarn and cats sleep. A cat grooms its fur."] * 3)
CARS = " ".join(["Engines burn fuel. Cars need tyres and fuel. A car engine has pistons."] * 3)


# ---------------------------------------------------------------------------- semantic
def test_semantic_chunker_splits_on_topic_shift():
    chunker = SemanticChunker(
        FakeClient().embed,
        breakpoint_percentile=85,
        min_chunk_chars=50,
        max_chunk_chars=2000,
        overlap_sentences=0,
    )
    chunks = chunker.split(CATS + " " + CARS)
    assert len(chunks) >= 2
    assert all(isinstance(chunk, Piece) for chunk in chunks)
    assert any("Cats" in chunk.text for chunk in chunks)
    assert any("Engines" in chunk.text for chunk in chunks)
    assert all(len(chunk.text) <= 2000 for chunk in chunks)


def test_semantic_chunker_prepends_overlap_sentence():
    chunker = SemanticChunker(
        FakeClient().embed,
        breakpoint_percentile=85,
        min_chunk_chars=10,
        max_chunk_chars=2000,
        overlap_sentences=1,
    )
    chunks = chunker.split(CATS + " " + CARS)
    assert len(chunks) >= 2
    last_sentence = split_sentences(chunks[0].text)[-1]
    assert chunks[1].text.startswith(last_sentence)


def test_semantic_chunker_edge_cases_and_validation():
    chunker = SemanticChunker(FakeClient().embed)
    assert chunker.split("") == []
    assert chunker.split("   \n\n  ") == []
    short = chunker.split("Only one sentence here.")
    assert len(short) == 1 and short[0].text == "Only one sentence here."
    with pytest.raises(ValueError):
        SemanticChunker(FakeClient().embed, min_chunk_chars=0)
    with pytest.raises(ValueError):
        SemanticChunker(FakeClient().embed, min_chunk_chars=500, max_chunk_chars=100)
    with pytest.raises(ValueError):
        SemanticChunker(FakeClient().embed, breakpoint_percentile=0)
    with pytest.raises(ValueError):
        SemanticChunker(FakeClient().embed, buffer_size=-1)
    with pytest.raises(ValueError):
        SemanticChunker(FakeClient().embed, overlap_sentences=-1)


def test_split_sentences_handles_paragraphs_and_long_sentences():
    assert split_sentences("First sentence. Second one!\n\nThird paragraph here?") == [
        "First sentence.",
        "Second one!",
        "Third paragraph here?",
    ]
    long_sentence = ("word " * 50).strip().capitalize() + "."
    parts = split_sentences(long_sentence, max_chars=40)
    assert len(parts) > 1
    assert all(len(part) <= 40 for part in parts)
    assert "".join(parts).replace(" ", "") == long_sentence.replace(" ", "")


# ---------------------------------------------------------------------------- recursive
def test_recursive_chunker_respects_size_overlap_and_content():
    sentences = [f"Item {i} covers topic {i % 5} briefly." for i in range(40)]
    text = " ".join(sentences)
    chunker = RecursiveChunker(chunk_size=160, chunk_overlap=50)
    chunks = [piece.text for piece in chunker.split(text)]

    assert len(chunks) > 5
    assert all(len(chunk) <= 160 for chunk in chunks)
    # Every item survives and stays in order (overlap may duplicate it in the next chunk).
    first_positions = [next(i for i, chunk in enumerate(chunks) if f"Item {n} " in chunk) for n in range(40)]
    assert first_positions == sorted(first_positions)
    # Each boundary carries the previous trailing sentence into the next chunk.
    for previous, current in zip(chunks, chunks[1:]):
        last_sentence = previous.split(". ")[-1]
        assert current.startswith(last_sentence)


def test_recursive_chunker_keeps_paragraphs_whole_when_they_fit():
    para1 = "Paragraph one explains the first idea in enough detail to stay intact."
    para2 = "Paragraph two explains the second idea in enough detail to stay intact."
    assert len(para1) + len(para2) + 2 > 120
    chunks = [piece.text for piece in RecursiveChunker(chunk_size=120, chunk_overlap=0).split(para1 + "\n\n" + para2)]
    assert chunks == [para1, para2]


def test_recursive_chunker_hard_splits_giant_tokens_and_validates():
    chunks = [piece.text for piece in RecursiveChunker(chunk_size=50, chunk_overlap=10).split("x" * 180)]
    assert len(chunks) >= 4
    assert all(len(chunk) <= 50 for chunk in chunks)
    assert set("".join(chunks)) == {"x"}
    chunker = RecursiveChunker()
    assert chunker.split("") == []
    assert chunker.split("   \n ") == []
    with pytest.raises(ValueError):
        RecursiveChunker(chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError):
        RecursiveChunker(chunk_size=100, chunk_overlap=100)
    with pytest.raises(ValueError):
        RecursiveChunker(chunk_size=100, chunk_overlap=-1)


# ---------------------------------------------------------------------------- markdown
MARKDOWN = """# Doc

Intro paragraph.

## Alpha

Alpha body sentence one. Alpha body sentence two.

### Inner

Inner body.

## Beta

Beta body.
"""


def test_markdown_chunker_tracks_section_metadata():
    pieces = MarkdownChunker(chunk_size=500, chunk_overlap=50).split(MARKDOWN)
    by_text = {piece.text: piece.section for piece in pieces}
    assert len(pieces) == 4
    assert any(piece.section == "Doc" and "Intro paragraph." in piece.text for piece in pieces)
    assert any(piece.section == "Doc > Alpha" and "Alpha body sentence one." in piece.text for piece in pieces)
    assert any(piece.section == "Doc > Alpha > Inner" and "Inner body." in piece.text for piece in pieces)
    assert any(piece.section == "Doc > Beta" and "Beta body." in piece.text for piece in pieces)
    assert by_text["## Beta\n\nBeta body."] == "Doc > Beta"


def test_markdown_chunker_drops_heading_only_sections_and_splits_long_sections():
    pieces = MarkdownChunker(chunk_size=500, chunk_overlap=50).split("# Title\n## A\nbody under a")
    assert len(pieces) == 1
    assert pieces[0].section == "Title > A"
    assert "body under a" in pieces[0].text

    long_body = " ".join(f"Sentence {i} adds detail about the topic." for i in range(20))
    pieces = MarkdownChunker(chunk_size=120, chunk_overlap=20).split("## Big\n\n" + long_body)
    assert len(pieces) > 1
    assert all(piece.section == "Big" for piece in pieces)
    assert all(len(piece.text) <= 120 for piece in pieces)


def test_markdown_chunker_plain_text_and_empty():
    chunker = MarkdownChunker()
    assert chunker.split("") == []
    pieces = chunker.split("Just plain text about things.")
    assert len(pieces) == 1 and pieces[0].section is None and pieces[0].text == "Just plain text about things."


def test_markdown_chunker_ignores_headings_inside_fenced_code_blocks():
    md = "# Guide\n\n```python\n# not a heading\nx = 1\n```\n\n~~~bash\n## also not a heading\necho ok\n~~~\n\nAfter code.\n"
    pieces = MarkdownChunker(chunk_size=500, chunk_overlap=50).split(md)
    assert len(pieces) == 1
    assert pieces[0].section == "Guide"
    assert "# not a heading" in pieces[0].text
    assert "## also not a heading" in pieces[0].text


# ---------------------------------------------------------------------------- fixed
def test_fixed_chunker_respects_size_and_keeps_words_intact():
    text = " ".join(f"word{i}" for i in range(120))
    chunks = [piece.text for piece in FixedChunker(chunk_size=80, chunk_overlap=20).split(text)]
    assert len(chunks) > 5
    assert all(len(chunk) <= 80 for chunk in chunks)
    # Every chunk is made of whole tokens (never starts or ends mid-word).
    for chunk in chunks:
        assert all(token.startswith("word") for token in chunk.split())
    joined = " " + " ".join(chunks) + " "
    for i in (0, 1, 50, 119):
        assert f" word{i} " in joined
    assert FixedChunker().split("   ") == []
    with pytest.raises(ValueError):
        FixedChunker(chunk_size=50, chunk_overlap=50)


# ---------------------------------------------------------------------------- factory
def test_make_chunker_factory_and_validation(make_settings, fake_client):
    assert CHUNKER_NAMES == ("semantic", "recursive", "markdown", "fixed")
    assert isinstance(make_chunker(make_settings(chunker="recursive")), RecursiveChunker)
    assert isinstance(make_chunker(make_settings(chunker="markdown")), MarkdownChunker)
    assert isinstance(make_chunker(make_settings(chunker="fixed")), FixedChunker)
    semantic = make_chunker(make_settings(chunker="semantic"), embed_fn=fake_client.embed)
    assert isinstance(semantic, SemanticChunker)
    with pytest.raises(ValueError, match="needs an embedding function"):
        make_chunker(make_settings(chunker="semantic"))
    with pytest.raises(ValueError, match="Unknown chunker"):
        make_chunker(make_settings(chunker="does-not-exist"))
    with pytest.raises(ValueError):
        make_chunker(make_settings(chunker="recursive", chunk_size=100, chunk_overlap=100))


def test_chunking_signature_tracks_only_chunking_settings(make_settings):
    base = make_settings(chunker="recursive")
    signature = chunking_signature(base)
    assert signature == chunking_signature(make_settings(chunker="recursive"))
    assert signature != chunking_signature(make_settings(chunker="recursive", chunk_size=901))
    assert signature != chunking_signature(make_settings(chunker="recursive", chunk_overlap=41))
    assert signature != chunking_signature(make_settings(chunker="fixed"))
    # Semantic-only and retrieval settings do not affect a recursive signature.
    assert signature == chunking_signature(make_settings(chunker="recursive", breakpoint_percentile=80.0))
    assert signature == chunking_signature(make_settings(chunker="recursive", top_k=999, alpha=0.1))
    # Semantic signatures ignore char-window settings and react to percentile changes.
    semantic = chunking_signature(make_settings(chunker="semantic"))
    assert semantic == chunking_signature(make_settings(chunker="semantic", chunk_size=999, chunk_overlap=1))
    assert semantic != chunking_signature(make_settings(chunker="semantic", breakpoint_percentile=80.0))

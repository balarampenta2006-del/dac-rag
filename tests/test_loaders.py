"""Tests for document loaders (TXT / MD / DOCX / PDF)."""
from __future__ import annotations

from pathlib import Path

import pytest

from rag.loaders import SUPPORTED_EXTENSIONS, load_file


def _make_pdf(path: Path, text: str) -> None:
    """Write a tiny valid single-page PDF containing `text` (Helvetica)."""
    content = f"BT /F1 18 Tf 72 720 Td ({text}) Tj ET".encode("latin-1")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n" + content + b"\nendstream",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for number, obj in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref_pos = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for offset in offsets[1:]:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n"
    ).encode()
    path.write_bytes(bytes(out))


def test_load_markdown_and_text_are_cleaned(tmp_path):
    md = tmp_path / "notes.md"
    md.write_text("# Title\n\nInforma-\ntion here.\x00\n", encoding="utf-8")
    segments = load_file(md)
    assert len(segments) == 1
    assert segments[0].page is None
    assert "Information here." in segments[0].text
    assert "\x00" not in segments[0].text

    bom_txt = tmp_path / "bom.txt"
    bom_txt.write_bytes("\ufeffHello world".encode("utf-8"))
    assert load_file(bom_txt)[0].text == "Hello world"

    empty = tmp_path / "empty.txt"
    empty.write_text("  \n\n \t ", encoding="utf-8")
    assert load_file(empty) == []


def test_load_docx_extracts_paragraphs_and_tables_in_order(tmp_path):
    from docx import Document

    path = tmp_path / "handbook.docx"
    doc = Document()
    doc.add_heading("Handbook", level=1)
    doc.add_paragraph("First paragraph.")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Item"
    table.cell(0, 1).text = "Value"
    table.cell(1, 0).text = "Stipend"
    table.cell(1, 1).text = "500 USD"
    doc.add_paragraph("Last paragraph.")
    doc.save(path)

    segments = load_file(path)
    assert len(segments) == 1 and segments[0].page is None
    text = segments[0].text
    assert "First paragraph." in text
    assert "Item | Value" in text
    assert "Stipend | 500 USD" in text
    assert "Last paragraph." in text
    assert text.index("First paragraph.") < text.index("Stipend | 500 USD") < text.index("Last paragraph.")

    empty_docx = tmp_path / "empty.docx"
    Document().save(empty_docx)
    assert load_file(empty_docx) == []


def test_load_pdf_returns_one_segment_per_non_empty_page(tmp_path):
    path = tmp_path / "sample.pdf"
    _make_pdf(path, "Hello RAG PDF")
    segments = load_file(path)
    assert len(segments) == 1
    assert segments[0].page == 1
    assert "Hello RAG PDF" in segments[0].text


def test_unsupported_extension_and_missing_file(tmp_path):
    assert ".pdf" in SUPPORTED_EXTENSIONS and ".docx" in SUPPORTED_EXTENSIONS
    with pytest.raises(ValueError, match="Unsupported file type"):
        load_file(tmp_path / "data.xyz")
    with pytest.raises(FileNotFoundError):
        load_file(tmp_path / "missing.md")

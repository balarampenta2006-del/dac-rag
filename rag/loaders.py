"""Document loaders: PDF, DOCX, TXT, MD, HTML, CSV, XLSX, JSON, XML, PPTX -> list of text segments."""
from __future__ import annotations

import csv
import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

# Core extensions (always available)
SUPPORTED_EXTENSIONS = {
    ".pdf", ".docx", ".txt", ".md", ".markdown",
    # Extended formats (require optional dependencies)
    ".html", ".htm", ".csv", ".xlsx", ".xls",
    ".json", ".jsonl", ".xml", ".pptx", ".ppt",
}


@dataclass
class Segment:
    """A contiguous piece of a document. `page` is set for PDFs so citations can point to it."""

    text: str
    page: Optional[int] = None
    metadata: Optional[dict[str, Any]] = None


def _clean(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", " ")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # de-hyphenate line-wrapped words
    return text.strip()


def _load_pdf(path: Path) -> list[Segment]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    segments: list[Segment] = []
    for i, page in enumerate(reader.pages, start=1):
        text = _clean(page.extract_text() or "")
        if text:
            segments.append(Segment(text, page=i))
    return segments


def _load_docx(path: Path) -> list[Segment]:
    """Extract paragraphs and tables in document order."""
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = Document(str(path))
    parts: list[str] = []
    for child in doc.element.body.iterchildren():
        tag = str(child.tag)
        if tag.endswith("}p"):
            text = Paragraph(child, doc).text.strip()
            if text:
                parts.append(text)
        elif tag.endswith("}tbl"):
            table = Table(child, doc)
            for row in table.rows:
                seen_tc: set[int] = set()
                cells: list[str] = []
                for cell in row.cells:
                    tc_id = id(cell._tc)
                    if tc_id in seen_tc:
                        continue
                    seen_tc.add(tc_id)
                    cells.append(cell.text.strip().replace("\n", " "))
                if any(cells):
                    parts.append(" | ".join(cells))
    text = _clean("\n\n".join(parts))
    return [Segment(text)] if text else []


def _load_html(path: Path) -> list[Segment]:
    """Load HTML file, extract main content, remove boilerplate."""
    try:
        from bs4 import BeautifulSoup
    except ImportError:
        raise ValueError("HTML support requires 'beautifulsoup4' and 'lxml'. Install with: pip install beautifulsoup4 lxml")

    html = path.read_text(encoding="utf-8-sig", errors="replace")
    soup = BeautifulSoup(html, "lxml")

    # Remove boilerplate
    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "noscript", "iframe"]):
        tag.decompose()

    # Try to find main content
    main = soup.find("main") or soup.find("article") or soup.find(role="main") or soup.body
    if main is None:
        main = soup

    text = _clean(main.get_text(separator="\n", strip=True))
    return [Segment(text)] if text else []


def _load_csv(path: Path) -> list[Segment]:
    """Load CSV file, each row as a segment with column headers as metadata."""
    segments: list[Segment] = []
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
        # Detect delimiter
        sample = f.read(4096)
        f.seek(0)
        sniffer = csv.Sniffer()
        delimiter = sniffer.sniff(sample).delimiter if sniffer.has_header(sample) else ","

        reader = csv.DictReader(f, delimiter=delimiter)
        headers = reader.fieldnames or []

        for i, row in enumerate(reader, start=1):
            # Format row as key: value pairs
            text_parts = [f"{h}: {row.get(h, '')}" for h in headers if row.get(h)]
            if not text_parts:
                continue
            text = _clean("\n".join(text_parts))
            segments.append(Segment(
                text,
                page=i,  # row number as "page"
                metadata={"row": i, "columns": headers}
            ))
    return segments


def _load_xlsx(path: Path) -> list[Segment]:
    """Load Excel file, each sheet as segments."""
    try:
        import openpyxl
    except ImportError:
        raise ValueError("Excel support requires 'openpyxl'. Install with: pip install openpyxl")

    segments: list[Segment] = []
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)

    for sheet_name in wb.sheetnames:
        ws = wb[sheet_name]
        rows = list(ws.iter_rows(values_only=True))
        if not rows:
            continue

        headers = [str(h) if h is not None else f"col_{i}" for i, h in enumerate(rows[0])]

        for row_idx, row in enumerate(rows[1:], start=1):
            cells = [str(c) if c is not None else "" for c in row]
            if not any(cells):
                continue

            text_parts = [f"{h}: {c}" for h, c in zip(headers, cells) if c]
            if not text_parts:
                continue
            text = _clean("\n".join(text_parts))
            segments.append(Segment(
                text,
                page=row_idx,
                metadata={"sheet": sheet_name, "row": row_idx, "columns": headers}
            ))

    wb.close()
    return segments


def _load_json(path: Path) -> list[Segment]:
    """Load JSON/JSONL file."""
    segments: list[Segment] = []
    text = path.read_text(encoding="utf-8-sig", errors="replace")

    if path.suffix.lower() == ".jsonl":
        for i, line in enumerate(text.splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                segments.append(Segment(
                    _clean(json.dumps(obj, ensure_ascii=False, indent=2)),
                    page=i,
                    metadata={"line": i}
                ))
            except json.JSONDecodeError:
                continue
    else:
        try:
            data = json.loads(text)
            if isinstance(data, list):
                for i, obj in enumerate(data, start=1):
                    segments.append(Segment(
                        _clean(json.dumps(obj, ensure_ascii=False, indent=2)),
                        page=i,
                        metadata={"index": i}
                    ))
            else:
                segments.append(Segment(
                    _clean(json.dumps(data, ensure_ascii=False, indent=2)),
                    page=1,
                    metadata={"type": type(data).__name__}
                ))
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON: {e}")

    return segments


def _load_xml(path: Path) -> list[Segment]:
    """Load XML file, extract text content with tag structure."""
    try:
        tree = ET.parse(path)
    except ET.ParseError as e:
        raise ValueError(f"Invalid XML: {e}")

    root = tree.getroot()
    segments: list[Segment] = []

    def elem_to_text(elem: ET.Element, prefix: str = "") -> str:
        parts = []
        tag = elem.tag.split("}")[-1]  # Remove namespace
        if elem.text and elem.text.strip():
            parts.append(f"{prefix}{tag}: {elem.text.strip()}")
        for child in elem:
            parts.append(elem_to_text(child, prefix + "  "))
        if elem.tail and elem.tail.strip():
            parts.append(elem.tail.strip())
        return "\n".join(parts)

    text = _clean(elem_to_text(root))
    if text:
        segments.append(Segment(text, page=1, metadata={"root_tag": root.tag}))
    return segments


def _load_pptx(path: Path) -> list[Segment]:
    """Load PowerPoint file, each slide as a segment."""
    try:
        from pptx import Presentation
    except ImportError:
        raise ValueError("PowerPoint support requires 'python-pptx'. Install with: pip install python-pptx")

    prs = Presentation(str(path))
    segments: list[Segment] = []

    for i, slide in enumerate(prs.slides, start=1):
        parts: list[str] = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                for para in shape.text_frame.paragraphs:
                    text = para.text.strip()
                    if text:
                        parts.append(text)
            if shape.has_table:
                table = shape.table
                for row in table.rows:
                    cells = [cell.text.strip() for cell in row.cells]
                    if any(cells):
                        parts.append(" | ".join(cells))
        text = _clean("\n".join(parts))
        if text:
            segments.append(Segment(text, page=i, metadata={"slide": i}))
    return segments


def _load_text(path: Path) -> list[Segment]:
    """Load plain text / markdown file."""
    text = _clean(path.read_text(encoding="utf-8-sig", errors="replace"))
    return [Segment(text)] if text else []


# Extension -> loader function mapping
_LOADERS: dict[str, callable] = {
    ".pdf": _load_pdf,
    ".docx": _load_docx,
    ".txt": _load_text,
    ".md": _load_text,
    ".markdown": _load_text,
    ".html": _load_html,
    ".htm": _load_html,
    ".csv": _load_csv,
    ".xlsx": _load_xlsx,
    ".xls": _load_xlsx,
    ".json": _load_json,
    ".jsonl": _load_json,
    ".xml": _load_xml,
    ".pptx": _load_pptx,
    ".ppt": _load_pptx,
}


def load_file(path: str | Path) -> list[Segment]:
    """Load a supported file into text segments. Raises ValueError for unsupported types."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    loader = _LOADERS.get(ext)
    if loader is None:
        raise ValueError(f"No loader for extension '{ext}'")
    return loader(path)


def load_directory(
    path: str | Path,
    *,
    recursive: bool = True,
    extensions: Optional[set[str]] = None,
    exclude: Optional[set[str]] = None,
) -> list[tuple[Path, list[Segment]]]:
    """Load all supported files in a directory.

    Returns list of (file_path, segments) tuples.
    """
    path = Path(path)
    if not path.is_dir():
        raise ValueError(f"Not a directory: {path}")

    exts = extensions or SUPPORTED_EXTENSIONS
    exclude_set = exclude or set()

    pattern = "**/*" if recursive else "*"
    files = [f for f in path.glob(pattern) if f.is_file() and f.suffix.lower() in exts and f.name not in exclude_set]

    results: list[tuple[Path, list[Segment]]] = []
    for file in sorted(files):
        try:
            segments = load_file(file)
            if segments:
                results.append((file, segments))
        except Exception as e:
            # Log but continue with other files
            print(f"Warning: Failed to load {file}: {e}")
    return results


__all__ = [
    "SUPPORTED_EXTENSIONS",
    "Segment",
    "load_file",
    "load_directory",
]
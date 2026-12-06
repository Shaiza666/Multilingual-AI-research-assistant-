"""PDF reading and page-aware chunk construction."""

from __future__ import annotations

import re
from pathlib import Path

from mira.chunking import chunk_pages, clean_page_text, remove_repeated_lines
from mira.errors import MiraError
from mira.textnorm import normalize_display
from mira.types import Chunk

_SAFE_ID = re.compile(r"[^A-Za-z0-9.\-]+")


def safe_doc_id(stem: str) -> str:
    """Turn a file stem into a citation document id."""
    cleaned = _SAFE_ID.sub("-", stem).strip("-")
    if not cleaned:
        raise MiraError(f"Cannot derive a document id from '{stem}'")
    return cleaned


def iter_pdfs(paths: list[str | Path]) -> list[Path]:
    """Expand files and directories into a unique list of PDF paths."""
    found: list[Path] = []
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            found.extend(sorted(p for p in path.glob("*.pdf") if p.is_file()))
        elif path.is_file() and path.suffix.lower() == ".pdf":
            found.append(path)
        else:
            raise MiraError(f"Not a PDF file or directory: {path}")
    unique: list[Path] = []
    seen: set[Path] = set()
    for path in found:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(path)
    return unique


def extract_pages(path: Path) -> tuple[str, list[str]]:
    """Return the PDF title and one raw string per page."""
    import pymupdf

    document = pymupdf.open(path)
    try:
        title = normalize_display(document.metadata.get("title") or "") or path.stem
        raw_pages = [page.get_text("text") or "" for page in document]
    finally:
        document.close()
    return title, raw_pages


def ingest_pdf(
    path: Path,
    chunk_words: int = 160,
    overlap_words: int = 40,
    min_words: int = 8,
    doc_id: str | None = None,
) -> list[Chunk]:
    """Clean one PDF and split it into page-aware chunks."""
    title, raw_pages = extract_pages(path)
    stripped = remove_repeated_lines(raw_pages)
    pages: list[tuple[int, str]] = []
    for number, text in enumerate(stripped, start=1):
        cleaned = clean_page_text(text)
        if len(cleaned.split()) < min_words:
            continue
        pages.append((number, cleaned))
    if not pages:
        raise MiraError(f"No extractable text in {path.name}")
    return chunk_pages(
        doc_id=doc_id or safe_doc_id(path.stem),
        title=title,
        pages=pages,
        source=path.name,
        chunk_words=chunk_words,
        overlap_words=overlap_words,
        min_words=min_words,
    )


_PAGE_MARK = re.compile(r"===== PAGE (\d+) =====")


def read_text_dump(path: Path) -> tuple[str, list[tuple[int, str]]]:
    """Read a page-marked text extract. Returns ``(title, [(page, raw text), ...])``."""
    raw = path.read_text(encoding="utf-8", errors="replace").replace("\x00", "")
    title = path.stem
    for line in raw.splitlines():
        if line.startswith("Title:"):
            title = line.split(":", 1)[1].strip() or title
            break
    marks = list(_PAGE_MARK.finditer(raw))
    if not marks:
        return title, [(1, raw)]
    pages: list[tuple[int, str]] = []
    for index, mark in enumerate(marks):
        start = mark.end()
        end = marks[index + 1].start() if index + 1 < len(marks) else len(raw)
        pages.append((int(mark.group(1)), raw[start:end]))
    return title, pages


def ingest_text_dump(
    path: Path,
    chunk_words: int = 160,
    overlap_words: int = 40,
    min_words: int = 8,
    doc_id: str | None = None,
) -> list[Chunk]:
    """Chunk one ``===== PAGE n =====`` extract with the same cleaner as a PDF."""
    title, raw_pages = read_text_dump(path)
    pages: list[tuple[int, str]] = []
    for number, text in raw_pages:
        cleaned = clean_page_text(text)
        if len(cleaned.split()) < min_words:
            continue
        pages.append((number, cleaned))
    if not pages:
        raise MiraError(f"No extractable text in {path.name}")
    return chunk_pages(
        doc_id=doc_id or safe_doc_id(path.stem),
        title=title,
        pages=pages,
        source=path.name,
        chunk_words=chunk_words,
        overlap_words=overlap_words,
        min_words=min_words,
    )


def ingest_paths(paths: list[str | Path], chunk_words: int, overlap_words: int, min_words: int) -> list[Chunk]:
    """Chunk every PDF under the given files and directories."""
    files = iter_pdfs(paths)
    if not files:
        raise MiraError("No PDF files found")
    chunks: list[Chunk] = []
    seen_docs: set[str] = set()
    for path in files:
        doc_id = safe_doc_id(path.stem)
        if doc_id in seen_docs:
            raise MiraError(f"Duplicate document id '{doc_id}' from {path.name}")
        seen_docs.add(doc_id)
        chunks.extend(
            ingest_pdf(
                path,
                chunk_words=chunk_words,
                overlap_words=overlap_words,
                min_words=min_words,
                doc_id=doc_id,
            )
        )
    return chunks

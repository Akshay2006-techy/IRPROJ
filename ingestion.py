"""Document ingestion and sliding-window chunking module."""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Any

from docx import Document as DocxDocument
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".txt", ".pdf", ".docx"}


def normalize_whitespace(text: str) -> str:
    """Collapse consecutive whitespace characters into single spaces."""
    return re.sub(r"\s+", " ", text).strip()


def sliding_window_chunk(
    text: str,
    doc_name: str,
    page_or_section: str = "Full Text",
    chunk_size: int = 150,
    overlap: int = 30,
    start_chunk_id: int = 0,
) -> list[dict[str, Any]]:
    """Split normalized text into overlapping word-based chunks with metadata."""
    cleaned = normalize_whitespace(text)
    if not cleaned:
        return []

    chunk_size = max(20, int(chunk_size))
    overlap = max(0, min(int(overlap), chunk_size - 1))
    step = chunk_size - overlap

    words = cleaned.split(" ")
    chunks: list[dict[str, Any]] = []
    cid = start_chunk_id

    if len(words) <= chunk_size:
        chunks.append(
            {
                "chunk_id": cid,
                "doc_name": doc_name,
                "page_or_section": page_or_section,
                "word_count": len(words),
                "text": cleaned,
            }
        )
        return chunks

    for start in range(0, len(words), step):
        window = words[start : start + chunk_size]
        if not window:
            break
        chunks.append(
            {
                "chunk_id": cid,
                "doc_name": doc_name,
                "page_or_section": page_or_section,
                "word_count": len(window),
                "text": " ".join(window),
            }
        )
        cid += 1
        if start + chunk_size >= len(words):
            break

    return chunks


def extract_segments_from_bytes(filename: str, content: bytes) -> list[tuple[str, str]]:
    """Extract (page_or_section, raw_text) pairs from TXT, PDF, or DOCX bytes."""
    ext = Path(filename).suffix.lower()
    if ext == ".txt":
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError:
            text = content.decode("latin-1", errors="replace")
        return [("Document", text)]

    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(content))
        segments: list[tuple[str, str]] = []
        for idx, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            if page_text.strip():
                segments.append((f"Page {idx}", page_text))
        return segments

    if ext == ".docx":
        doc = DocxDocument(io.BytesIO(content))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        return [("Document", "\n".join(paragraphs))] if paragraphs else []

    raise ValueError(f"Unsupported file type '{ext}'. Supported: .txt, .pdf, .docx")


def ingest_bytes(
    filename: str,
    content: bytes,
    chunk_size: int = 150,
    overlap: int = 30,
    start_chunk_id: int = 0,
) -> list[dict[str, Any]]:
    """Ingest a file from bytes and return chunk dictionaries."""
    segments = extract_segments_from_bytes(filename, content)
    all_chunks: list[dict[str, Any]] = []
    next_id = start_chunk_id

    for section_label, raw_text in segments:
        section_chunks = sliding_window_chunk(
            text=raw_text,
            doc_name=filename,
            page_or_section=section_label,
            chunk_size=chunk_size,
            overlap=overlap,
            start_chunk_id=next_id,
        )
        all_chunks.extend(section_chunks)
        next_id += len(section_chunks)

    return all_chunks


def ingest_raw_text(
    doc_name: str,
    raw_text: str,
    chunk_size: int = 150,
    overlap: int = 30,
    start_chunk_id: int = 0,
) -> list[dict[str, Any]]:
    """Ingest pasted raw text into overlapping chunks."""
    clean_name = doc_name.strip() or "Pasted_Document.txt"
    return sliding_window_chunk(
        text=raw_text,
        doc_name=clean_name,
        page_or_section="Pasted Text",
        chunk_size=chunk_size,
        overlap=overlap,
        start_chunk_id=start_chunk_id,
    )


def ingest_directory(
    directory: str | Path,
    chunk_size: int = 150,
    overlap: int = 30,
    start_chunk_id: int = 0,
) -> list[dict[str, Any]]:
    """Ingest all supported files from a directory in deterministic order."""
    dir_path = Path(directory)
    if not dir_path.exists():
        return []

    all_chunks: list[dict[str, Any]] = []
    next_id = start_chunk_id

    for file_path in sorted(dir_path.iterdir()):
        if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
            file_chunks = ingest_bytes(
                filename=file_path.name,
                content=file_path.read_bytes(),
                chunk_size=chunk_size,
                overlap=overlap,
                start_chunk_id=next_id,
            )
            all_chunks.extend(file_chunks)
            next_id += len(file_chunks)

    return all_chunks

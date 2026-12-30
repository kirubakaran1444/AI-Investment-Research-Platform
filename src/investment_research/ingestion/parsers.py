"""Document parsers for PDF, Markdown, TXT, and CSV with page/section tracking."""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from pathlib import Path

from investment_research.core.exceptions import ValidationError


@dataclass
class ExtractedSection:
    page_number: int
    section: str
    text: str


def extract_document_sections(file_path: Path) -> tuple[list[ExtractedSection], dict]:
    """Extract normalized sections and basic extraction quality stats."""
    ext = file_path.suffix.lower()
    if ext == ".pdf":
        sections = _parse_pdf(file_path)
    elif ext in {".md", ".markdown"}:
        sections = _parse_markdown(file_path.read_text(encoding="utf-8", errors="replace"))
    elif ext == ".txt":
        sections = _parse_text(file_path.read_text(encoding="utf-8", errors="replace"))
    elif ext == ".csv":
        sections = _parse_csv(file_path.read_text(encoding="utf-8", errors="replace"))
    else:
        raise ValidationError(f"Unsupported file extension: {ext}")

    non_empty = [s for s in sections if s.text.strip()]
    if not non_empty:
        raise ValidationError(
            "Document extraction produced no readable text (scanned PDFs require OCR extension)."
        )

    total_chars = sum(len(s.text) for s in non_empty)
    page_count = max(s.page_number for s in non_empty)
    quality = {
        "total_chars": total_chars,
        "section_count": len(non_empty),
        "page_count": page_count,
        "empty_warning": total_chars < 50,
    }
    return non_empty, quality


def _parse_pdf(path: Path) -> list[ExtractedSection]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    sections: list[ExtractedSection] = []
    for idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            sections.append(ExtractedSection(page_number=idx, section=f"Page {idx}", text=text))
    return sections


def _parse_markdown(raw_text: str) -> list[ExtractedSection]:
    sections: list[ExtractedSection] = []
    current_heading = "Overview"
    buffer: list[str] = []
    for line in raw_text.splitlines():
        if line.lstrip().startswith("#"):
            if buffer:
                body = "\n".join(buffer).strip()
                if body:
                    sections.append(
                        ExtractedSection(page_number=1, section=current_heading, text=body)
                    )
                buffer = []
            current_heading = line.lstrip("# ").strip() or "Overview"
        else:
            buffer.append(line)
    if buffer:
        body = "\n".join(buffer).strip()
        if body:
            sections.append(ExtractedSection(page_number=1, section=current_heading, text=body))
    return sections


def _parse_text(raw_text: str) -> list[ExtractedSection]:
    paragraphs = [p.strip() for p in raw_text.split("\n\n") if p.strip()]
    if not paragraphs:
        return []
    return [ExtractedSection(page_number=1, section="Body", text="\n\n".join(paragraphs))]


def _parse_csv(raw_text: str) -> list[ExtractedSection]:
    reader = csv.reader(io.StringIO(raw_text))
    rows = [", ".join(cell.strip() for cell in row) for row in reader if any(row)]
    if not rows:
        return []
    return [ExtractedSection(page_number=1, section="Table Data", text="\n".join(rows))]

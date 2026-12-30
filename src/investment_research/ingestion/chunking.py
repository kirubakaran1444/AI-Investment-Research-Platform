"""Structure-aware and recursive text chunking with overlap."""

from __future__ import annotations

from dataclasses import dataclass

from investment_research.ingestion.parsers import ExtractedSection


@dataclass
class TextChunk:
    chunk_index: int
    page_number: int
    section: str
    content: str
    token_estimate: int


def chunk_sections(
    sections: list[ExtractedSection],
    chunk_size: int = 700,
    chunk_overlap: int = 120,
) -> list[TextChunk]:
    """Split extracted sections into overlapping chunks preserving page and heading."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    chunks: list[TextChunk] = []
    idx = 0
    for sec in sections:
        text = sec.text.strip()
        if not text:
            continue
        if len(text) <= chunk_size:
            chunks.append(
                TextChunk(
                    chunk_index=idx,
                    page_number=sec.page_number,
                    section=sec.section,
                    content=text,
                    token_estimate=max(1, len(text) // 4),
                )
            )
            idx += 1
            continue

        start = 0
        while start < len(text):
            end = min(len(text), start + chunk_size)
            if end < len(text):
                # Prefer breaking at paragraph, sentence, or whitespace boundary
                for sep in ("\n\n", ". ", "\n", " "):
                    pos = text.rfind(sep, start + chunk_size // 2, end)
                    if pos != -1:
                        end = pos + len(sep)
                        break
            piece = text[start:end].strip()
            if piece:
                chunks.append(
                    TextChunk(
                        chunk_index=idx,
                        page_number=sec.page_number,
                        section=sec.section,
                        content=piece,
                        token_estimate=max(1, len(piece) // 4),
                    )
                )
                idx += 1
            if end >= len(text):
                break
            start = max(start + 1, end - chunk_overlap)
    return chunks

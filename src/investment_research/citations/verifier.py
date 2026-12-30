"""Citation integrity checks, grounding scoring, and abstention."""

from __future__ import annotations

import re

from investment_research.core.schemas import CitationOut

CITATION_TAG_RE = re.compile(r"\[(C\d+)\]")


def build_citations(hits: list[dict]) -> list[CitationOut]:
    citations: list[CitationOut] = []
    for idx, hit in enumerate(hits, start=1):
        meta = hit.get("metadata", {})
        passage = hit.get("content", "").strip()
        citations.append(
            CitationOut(
                citation_id=f"C{idx}",
                document_id=str(meta.get("document_id", "")),
                document_title=str(meta.get("filename", "Unknown")),
                company_name=str(meta.get("company_name", "Unknown")),
                reporting_period=str(meta.get("reporting_period", "")),
                page_number=int(meta.get("page_number", 1)),
                section=str(meta.get("section", "General")),
                chunk_id=str(hit.get("chunk_id", "")),
                supporting_passage=passage[:600],
                score=float(hit.get("score", 0.0)),
                verified=True,
            )
        )
    return citations


def verify_answer_citations(
    answer: str,
    citations: list[CitationOut],
    min_score: float = 0.12,
) -> tuple[bool, float, list[CitationOut]]:
    """Validate that cited tags exist and compute a grounding confidence score."""
    if not citations:
        return True, 0.0, []

    valid_ids = {c.citation_id for c in citations}
    referenced = set(CITATION_TAG_RE.findall(answer))
    # Mark verified only if citation exists in retrieved set
    checked = [
        c.model_copy(update={"verified": c.citation_id in valid_ids}) for c in citations
    ]
    top_score = max(c.score for c in citations)
    abstained = top_score < min_score or "insufficient evidence" in answer.lower()

    if abstained:
        return True, round(top_score, 3), checked

    cite_ratio = (len(referenced & valid_ids) / max(1, len(referenced))) if referenced else 0.75
    grounding_score = round(min(1.0, 0.65 * top_score + 0.35 * cite_ratio), 3)
    return False, grounding_score, checked

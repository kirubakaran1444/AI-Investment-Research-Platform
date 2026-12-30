"""Unit tests for chunking, metadata, BM25, citations, and contradiction detection."""

from __future__ import annotations

from investment_research.citations.verifier import build_citations, verify_answer_citations
from investment_research.ingestion.chunking import chunk_sections
from investment_research.ingestion.metadata import extract_metadata
from investment_research.ingestion.parsers import ExtractedSection
from investment_research.knowledge_graph.extractor import detect_contradictions
from investment_research.retrieval.bm25 import bm25_rank


def test_chunk_sections_overlap():
    long_text = "Meridian revenue grew strongly in FY2025. " * 40
    chunks = chunk_sections(
        [ExtractedSection(page_number=2, section="Financials", text=long_text)],
        chunk_size=300,
        chunk_overlap=60,
    )
    assert len(chunks) >= 3
    assert all(c.page_number == 2 and c.section == "Financials" for c in chunks)


def test_extract_metadata_headers():
    text = (
        "# Sample\n"
        "Company: Meridian Cloud Technologies\n"
        "Ticker: MCT\n"
        "Document Type: annual_report\n"
        "Reporting Period: FY2025\n"
        "Publication Date: 2026-02-18\n"
        "Currency: USD\n"
    )
    meta = extract_metadata("mct.md", text, text.encode("utf-8"))
    assert meta.company_id == "MCT"
    assert meta.company_name == "Meridian Cloud Technologies"
    assert meta.reporting_period == "FY2025"
    assert meta.currency == "USD"
    assert len(meta.content_hash) == 64


def test_bm25_ranks_relevant_first():
    cands = [
        {"chunk_id": "1", "content": "Unrelated shipping logistics news."},
        {"chunk_id": "2", "content": "Meridian Cloud reported operating margin of 17.0% in FY2025."},
    ]
    ranked = bm25_rank("operating margin FY2025", cands)
    assert ranked[0][0]["chunk_id"] == "2"


def test_citation_verification_and_abstention():
    hits = [
        {
            "chunk_id": "doc1_c0",
            "content": "Total revenue reached USD 1,092 million.",
            "score": 0.82,
            "metadata": {"document_id": "doc1", "filename": "report.md", "page_number": 1},
        }
    ]
    cits = build_citations(hits)
    abstained, score, checked = verify_answer_citations("Revenue was 1,092M [C1].", cits)
    assert abstained is False
    assert score > 0.5
    assert checked[0].verified is True

    abstained2, _, _ = verify_answer_citations("Insufficient evidence in the indexed documents.", cits)
    assert abstained2 is True


def test_detect_contradictions():
    metrics = [
        {
            "company_name": "Meridian Cloud Technologies",
            "metric_name": "operating_margin",
            "value": 17.0,
            "unit": "%",
            "period": "FY2025",
            "filename": "annual.md",
            "document_id": "d1",
            "evidence_snippet": "operating margin of 17.0%",
        },
        {
            "company_name": "Meridian Cloud Technologies",
            "metric_name": "operating_margin",
            "value": 14.2,
            "unit": "%",
            "period": "FY2025",
            "filename": "memo.md",
            "document_id": "d2",
            "evidence_snippet": "operating margin at 14.2%",
        },
    ]
    conflicts = detect_contradictions(metrics)
    assert len(conflicts) == 1
    assert conflicts[0]["metric_name"] == "operating_margin"
    assert [v["value"] for v in conflicts[0]["values"]] == [14.2, 17.0]


def test_eval_metrics_and_sft_dataset(tmp_path):
    from investment_research.evaluation.metrics import (
        ndcg_at_k,
        precision_at_k,
        recall_at_k,
        reciprocal_rank,
        term_coverage,
    )
    from investment_research.fine_tuning.dataset import build_sft_dataset

    flags = [False, True, False, True]
    assert precision_at_k(flags, 2) == 0.5
    assert recall_at_k(flags, 2, 4) == 1.0
    assert reciprocal_rank(flags) == 0.5
    assert ndcg_at_k(flags, 4) > 0.0
    assert term_coverage("Revenue was 1,092 million (+30%)", ["1,092 million", "30%"]) == 1.0

    manifest = build_sft_dataset(str(tmp_path / "ds"))
    assert manifest["counts"]["total"] >= 10
    assert manifest["counts"]["train"] > 0
    assert manifest["counts"]["val"] > 0
    assert manifest["counts"]["test"] > 0
    assert len(manifest["sha256"]["train"]) == 64

"""End-to-end integration tests: ingestion -> ChromaDB -> hybrid RAG -> KG -> Obsidian."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from investment_research.core.exceptions import DuplicateDocumentError, VaultConflictError
from investment_research.core.schemas import ObsidianSyncRequest, ResearchQueryRequest
from investment_research.services.research_service import ResearchService


def test_full_sample_workflow_via_service(service: ResearchService):
    sample_dir = Path("data/sample")
    for path in sorted(sample_dir.glob("*.md")):
        res = service.ingest_bytes(path.name, path.read_bytes(), source="sample")
        assert res["processing_status"] == "indexed"
        assert res["chunk_count"] >= 1

    # Duplicate protection
    first_file = next(sample_dir.glob("*.md"))
    with pytest.raises(DuplicateDocumentError):
        service.ingest_bytes(first_file.name, first_file.read_bytes())

    # Hybrid RAG query (CPU-safe fallback)
    resp = service.query(
        ResearchQueryRequest(
            question="What was Meridian Cloud Technologies revenue and operating margin in FY2025?",
            use_llm=False,
            retrieval_mode="hybrid",
        )
    )
    assert resp.abstained is False
    assert len(resp.citations) >= 1
    assert "1,092" in resp.answer or any("1,092" in c.supporting_passage for c in resp.citations)

    # Knowledge graph & contradiction detection
    stats = service.kg.stats()
    assert stats["node_count"] > 5
    assert stats["edge_count"] > 5
    contradictions = service.kg.get_contradictions("Meridian")
    assert len(contradictions) >= 1

    # Obsidian preview + sync + idempotency
    req = ObsidianSyncRequest(
        note_type="research",
        title="Meridian FY2025 Check",
        question=resp.question,
        summary=resp.answer,
        company_name="Meridian Cloud Technologies",
        citations=resp.citations,
        contradictions=contradictions,
    )
    preview = service.obsidian.preview(req)
    assert "generated_by: ai-investment-research-synthesis" in preview["markdown"]

    sync1 = service.sync_obsidian(req)
    assert sync1["status"] == "synced"
    sync2 = service.sync_obsidian(req)
    assert sync2["note_id"] == sync1["note_id"]

    # Refuse overwrite of user-authored note
    user_note = Path(service.settings.obsidian_vault_path) / "03-Research-Reports" / "manual-note.md"
    user_note.write_text("# My Hand-Written Note\nDo not overwrite.", encoding="utf-8")
    with pytest.raises(VaultConflictError):
        service.sync_obsidian(
            ObsidianSyncRequest(note_type="research", title="Manual Note", summary="New content")
        )


def test_api_endpoints_end_to_end(client: TestClient):
    assert client.get("/health").status_code == 200
    system_info = client.get("/api/v1/system/info")
    assert system_info.status_code == 200
    assert system_info.json()["max_upload_size_mb"] == 25
    sample = Path("data/sample/meridian_cloud_fy2025_annual_report.md")
    up = client.post(
        "/api/v1/documents/upload",
        files={"file": (sample.name, sample.read_bytes(), "text/markdown")},
    )
    assert up.status_code == 201
    doc_id = up.json()["document_id"]

    docs = client.get("/api/v1/documents")
    assert docs.status_code == 200
    assert any(d["document_id"] == doc_id for d in docs.json())

    q = client.post(
        "/api/v1/research/query",
        json={
            "question": "Who is the CEO of Meridian Cloud Technologies?",
            "use_llm": False,
            "retrieval_mode": "hybrid",
        },
    )
    assert q.status_code == 200
    assert q.json()["abstained"] is False

    # Delete cleans up DB, Chroma, KG
    dl = client.delete(f"/api/v1/documents/{doc_id}")
    assert dl.status_code == 200
    assert client.get("/api/v1/documents").json() == []

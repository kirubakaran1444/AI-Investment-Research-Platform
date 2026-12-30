"""FastAPI route definitions for /health, /ready, and /api/v1/*."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, Depends, File, Header, Query, UploadFile

from investment_research.core.exceptions import AuthError, NotFoundError
from investment_research.core.schemas import (
    CompareRequest,
    DocumentDetail,
    DocumentSummary,
    LoginRequest,
    ModelSelectRequest,
    ObsidianSyncRequest,
    ResearchQueryRequest,
    ResearchQueryResponse,
    SearchRequest,
    UserRegisterRequest,
)
from investment_research.security.auth import (
    create_access_token,
    decode_access_token,
    require_role,
)
from investment_research.services.research_service import ResearchService

router = APIRouter()


def get_service() -> ResearchService:
    from investment_research.api.main import app_service

    return app_service


def get_actor(
    authorization: str | None = Header(default=None),
    service: ResearchService = Depends(get_service),
) -> dict[str, str]:
    if not service.settings.auth_enabled:
        return {"username": "local-user", "role": "admin"}
    if not authorization or not authorization.startswith("Bearer "):
        raise AuthError("Missing Bearer token")
    token = authorization.removeprefix("Bearer ").strip()
    claims = decode_access_token(token, service.settings.secret_key)
    return {"username": str(claims.get("sub", "user")), "role": str(claims.get("role", "viewer"))}


# ---------- System ----------
@router.get("/health", tags=["system"])
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/ready", tags=["system"])
def ready(service: ResearchService = Depends(get_service)) -> dict[str, Any]:
    return {"status": "ready", "vector_chunks": service.vector_store.count()}


@router.get("/api/v1/system/info", tags=["system"])
def system_info(service: ResearchService = Depends(get_service)) -> dict[str, Any]:
    return service.system_info()


# ---------- Auth ----------
@router.post("/api/v1/auth/register", status_code=201, tags=["auth"])
def register(req: UserRegisterRequest, service: ResearchService = Depends(get_service)) -> dict[str, str]:
    return service.register_user(req.username, req.password, req.role)


@router.post("/api/v1/auth/login", tags=["auth"])
def login(req: LoginRequest, service: ResearchService = Depends(get_service)) -> dict[str, str]:
    user = service.authenticate_user(req.username, req.password)
    if not user:
        raise AuthError("Invalid username or password")
    token = create_access_token(
        subject=user.username,
        role=user.role,
        secret_key=service.settings.secret_key,
        expire_minutes=service.settings.access_token_expire_minutes,
    )
    return {"access_token": token, "token_type": "bearer", "role": user.role}


# ---------- Documents ----------
@router.post("/api/v1/documents/upload", status_code=201, tags=["documents"])
async def upload_document(
    file: UploadFile = File(...),
    actor: dict[str, str] = Depends(get_actor),
    service: ResearchService = Depends(get_service),
) -> dict[str, Any]:
    require_role(actor["role"], "researcher")
    raw = await file.read()
    return service.ingest_bytes(
        filename=file.filename or "upload.txt",
        content_bytes=raw,
        source="upload",
        actor=actor["username"],
    )


@router.get("/api/v1/documents", response_model=list[DocumentSummary], tags=["documents"])
def list_documents(service: ResearchService = Depends(get_service)) -> list[DocumentSummary]:
    return [
        DocumentSummary(
            document_id=d.document_id,
            filename=d.filename,
            company_id=d.company_id,
            company_name=d.company_name,
            document_type=d.document_type,
            reporting_period=d.reporting_period,
            publication_date=d.publication_date,
            currency=d.currency,
            content_hash=d.content_hash,
            processing_status=d.processing_status,
            chunk_count=d.chunk_count,
            page_count=d.page_count,
            ingestion_timestamp=d.ingestion_timestamp,
        )
        for d in service.list_documents()
    ]


@router.get("/api/v1/documents/{document_id}", response_model=DocumentDetail, tags=["documents"])
def get_document(document_id: str, service: ResearchService = Depends(get_service)) -> DocumentDetail:
    d = service.get_document(document_id)
    return DocumentDetail(
        document_id=d.document_id,
        filename=d.filename,
        company_id=d.company_id,
        company_name=d.company_name,
        document_type=d.document_type,
        reporting_period=d.reporting_period,
        publication_date=d.publication_date,
        currency=d.currency,
        content_hash=d.content_hash,
        processing_status=d.processing_status,
        chunk_count=d.chunk_count,
        page_count=d.page_count,
        ingestion_timestamp=d.ingestion_timestamp,
        source=d.source,
        license_information=d.license_information,
        access_classification=d.access_classification,
        extraction_quality=json.loads(d.extraction_quality_json or "{}"),
    )


@router.delete("/api/v1/documents/{document_id}", tags=["documents"])
def delete_document(
    document_id: str,
    actor: dict[str, str] = Depends(get_actor),
    service: ResearchService = Depends(get_service),
) -> dict[str, str]:
    require_role(actor["role"], "researcher")
    return service.delete_document(document_id, actor=actor["username"])


# ---------- Research & Search ----------
@router.post("/api/v1/research/query", response_model=ResearchQueryResponse, tags=["research"])
def research_query(
    req: ResearchQueryRequest,
    actor: dict[str, str] = Depends(get_actor),
    service: ResearchService = Depends(get_service),
) -> ResearchQueryResponse:
    return service.query(req, actor=actor["username"])


@router.post("/api/v1/research/compare", tags=["research"])
def research_compare(
    req: CompareRequest,
    service: ResearchService = Depends(get_service),
) -> dict[str, Any]:
    return service.compare_companies(req)


@router.get("/api/v1/research/history", tags=["research"])
def research_history(
    limit: int = Query(default=20, ge=1, le=100),
    service: ResearchService = Depends(get_service),
) -> list[dict[str, Any]]:
    return service.history(limit=limit)


@router.post("/api/v1/search/semantic", tags=["search"])
def semantic_search(req: SearchRequest, service: ResearchService = Depends(get_service)) -> list[dict[str, Any]]:
    return service.retriever.retrieve(
        query=req.query,
        top_k=req.top_k,
        mode="dense",
        company_filter=req.company_filter,
        period_filter=req.period_filter,
    )


@router.post("/api/v1/search/hybrid", tags=["search"])
def hybrid_search(req: SearchRequest, service: ResearchService = Depends(get_service)) -> list[dict[str, Any]]:
    return service.retriever.retrieve(
        query=req.query,
        top_k=req.top_k,
        mode="hybrid",
        company_filter=req.company_filter,
        period_filter=req.period_filter,
    )


# ---------- Knowledge Graph ----------
@router.get("/api/v1/graph/entities", tags=["knowledge_graph"])
def graph_entities(
    entity_type: str | None = None,
    service: ResearchService = Depends(get_service),
) -> list[dict[str, Any]]:
    return service.kg.list_entities(entity_type=entity_type)


@router.get("/api/v1/graph/relationships", tags=["knowledge_graph"])
def graph_relationships(
    relation: str | None = None,
    service: ResearchService = Depends(get_service),
) -> list[dict[str, Any]]:
    return service.kg.list_relationships(relation=relation)


@router.get("/api/v1/graph/contradictions", tags=["knowledge_graph"])
def graph_contradictions(
    company: str | None = None,
    service: ResearchService = Depends(get_service),
) -> list[dict[str, Any]]:
    return service.kg.get_contradictions(company_filter=company)


@router.post("/api/v1/graph/query", tags=["knowledge_graph"])
def graph_query(payload: dict[str, str], service: ResearchService = Depends(get_service)) -> dict[str, Any]:
    term = payload.get("term", "").strip()
    if not term:
        raise NotFoundError("Query 'term' is required")
    return service.kg.query_entity(term)


# ---------- Models ----------
@router.get("/api/v1/models", tags=["models"])
def list_models(service: ResearchService = Depends(get_service)) -> dict[str, Any]:
    return {
        "active_model": service.slm_client.model,
        "ollama_available": service.slm_client.is_available(),
        "models": service.slm_client.list_models(),
    }


@router.post("/api/v1/models/select", tags=["models"])
def select_model(
    req: ModelSelectRequest,
    actor: dict[str, str] = Depends(get_actor),
    service: ResearchService = Depends(get_service),
) -> dict[str, str]:
    require_role(actor["role"], "researcher")
    service.slm_client.model = req.model_name
    return {"active_model": service.slm_client.model}


# ---------- Obsidian ----------
@router.get("/api/v1/obsidian/status", tags=["obsidian"])
def obsidian_status(service: ResearchService = Depends(get_service)) -> dict[str, Any]:
    return service.obsidian.status()


@router.get("/api/v1/obsidian/notes", tags=["obsidian"])
def obsidian_notes(service: ResearchService = Depends(get_service)) -> list[dict[str, Any]]:
    return service.obsidian.list_notes()


@router.post("/api/v1/obsidian/preview", tags=["obsidian"])
def obsidian_preview(
    req: ObsidianSyncRequest,
    service: ResearchService = Depends(get_service),
) -> dict[str, Any]:
    return service.obsidian.preview(req)


@router.post("/api/v1/obsidian/sync", tags=["obsidian"])
def obsidian_sync(
    req: ObsidianSyncRequest,
    actor: dict[str, str] = Depends(get_actor),
    service: ResearchService = Depends(get_service),
) -> dict[str, Any]:
    require_role(actor["role"], "researcher")
    return service.sync_obsidian(req, actor=actor["username"])


# ---------- Document Chunks, Evaluation, Audit & Fine-Tuning ----------
@router.get("/api/v1/documents/{document_id}/chunks", tags=["documents"])
def document_chunks(
    document_id: str,
    service: ResearchService = Depends(get_service),
) -> list[dict[str, Any]]:
    from investment_research.database.models import DocumentChunk

    service.get_document(document_id)  # raises 404 if missing
    with service.db.new_session() as session:
        rows = (
            session.query(DocumentChunk)
            .filter_by(document_id=document_id)
            .order_by(DocumentChunk.chunk_index.asc())
            .all()
        )
        return [
            {
                "chunk_id": r.chunk_id,
                "chunk_index": r.chunk_index,
                "page_number": r.page_number,
                "section": r.section,
                "token_estimate": r.token_estimate,
                "content": r.content,
            }
            for r in rows
        ]


@router.post("/api/v1/evaluation/run", tags=["evaluation"])
def run_evaluation(
    top_k: int = Query(default=5, ge=1, le=15),
    actor: dict[str, str] = Depends(get_actor),
    service: ResearchService = Depends(get_service),
) -> dict[str, Any]:
    from investment_research.evaluation.runner import run_ablation_evaluation

    require_role(actor["role"], "researcher")
    report = run_ablation_evaluation(service.retriever, top_k=top_k)
    with service.db.new_session() as session:
        service._audit(
            session,
            "evaluation.run",
            actor=actor["username"],
            details={"top_k": top_k, "case_count": report["case_count"]},
        )
    return report


@router.get("/api/v1/evaluation/results", tags=["evaluation"])
def get_evaluation_results() -> dict[str, Any]:
    from pathlib import Path

    p = Path("artifacts/evaluation/latest_rag_eval.json")
    if not p.exists():
        return {"status": "not_run", "message": "POST /api/v1/evaluation/run to execute benchmark."}
    return json.loads(p.read_text(encoding="utf-8"))


@router.get("/api/v1/audit/events", tags=["governance"])
def list_audit_events(
    limit: int = Query(default=50, ge=1, le=200),
    actor: dict[str, str] = Depends(get_actor),
    service: ResearchService = Depends(get_service),
) -> list[dict[str, Any]]:
    from investment_research.database.models import AuditEvent

    require_role(actor["role"], "viewer")
    with service.db.new_session() as session:
        rows = (
            session.query(AuditEvent)
            .order_by(AuditEvent.created_at.desc())
            .limit(limit)
            .all()
        )
        return [
            {
                "event_id": r.event_id,
                "action": r.action,
                "actor": r.actor,
                "resource_id": r.resource_id,
                "details": json.loads(r.details_json or "{}"),
                "created_at": r.created_at.isoformat(),
            }
            for r in rows
        ]


@router.get("/api/v1/finetuning/dataset", tags=["fine_tuning"])
def finetuning_dataset_manifest() -> dict[str, Any]:
    from pathlib import Path

    from investment_research.fine_tuning.dataset import build_sft_dataset

    manifest_path = Path("training/datasets/manifest.json")
    if not manifest_path.exists():
        return build_sft_dataset("training/datasets")
    return json.loads(manifest_path.read_text(encoding="utf-8"))

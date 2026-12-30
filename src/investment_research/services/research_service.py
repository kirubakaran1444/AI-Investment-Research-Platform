"""Application service layer coordinating ingestion, RAG, KG, Obsidian, and auditing."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from investment_research.config.settings import Settings
from investment_research.core.exceptions import DuplicateDocumentError, NotFoundError
from investment_research.core.schemas import (
    CompareRequest,
    ObsidianSyncRequest,
    ResearchQueryRequest,
    ResearchQueryResponse,
)
from investment_research.database.models import (
    AuditEvent,
    Document,
    DocumentChunk,
    ResearchQueryRecord,
    User,
)
from investment_research.database.session import DatabaseManager
from investment_research.embeddings.provider import build_embedding_provider
from investment_research.ingestion.chunking import chunk_sections
from investment_research.ingestion.metadata import compute_content_hash, extract_metadata
from investment_research.ingestion.parsers import extract_document_sections
from investment_research.knowledge_graph.store import KnowledgeGraphStore
from investment_research.obsidian.vault import ObsidianVaultManager
from investment_research.rag.pipeline import ResearchRAGPipeline
from investment_research.retrieval.hybrid import HybridRetriever
from investment_research.retrieval.vector_store import ChromaVectorStore
from investment_research.security.auth import hash_password, verify_password
from investment_research.security.file_validation import validate_upload
from investment_research.slm.client import OllamaSLMClient


class ResearchService:
    """Single orchestration entrypoint injected into FastAPI routes and scripts."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.db = DatabaseManager(settings.database_url)
        self.db.init_db()

        self.embedding_provider = build_embedding_provider(
            provider_name=settings.embedding_provider,
            ollama_base_url=settings.ollama_base_url,
            ollama_model=settings.ollama_embedding_model,
        )
        self.vector_store = ChromaVectorStore(
            persist_dir=settings.chroma_persist_dir,
            collection_name=settings.chroma_collection_name,
            embedding_provider=self.embedding_provider,
        )
        self.retriever = HybridRetriever(self.vector_store)
        self.slm_client = OllamaSLMClient(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            timeout_seconds=settings.ollama_timeout_seconds,
            enable_fallback=settings.enable_llm_fallback,
        )
        self.rag = ResearchRAGPipeline(
            retriever=self.retriever,
            slm_client=self.slm_client,
            min_similarity_score=settings.min_similarity_score,
        )
        self.kg = KnowledgeGraphStore(settings.graph_storage_path)
        self.obsidian = ObsidianVaultManager(settings.obsidian_vault_path)

    def _audit(
        self,
        session: Session,
        action: str,
        actor: str = "local-user",
        resource_id: str = "",
        details: dict[str, Any] | None = None,
    ) -> None:
        event = AuditEvent(
            event_id=f"evt_{uuid.uuid4().hex[:12]}",
            action=action,
            actor=actor,
            resource_id=resource_id,
            details_json=json.dumps(details or {}),
        )
        session.add(event)
        session.commit()

    # ---------- Auth ----------
    def register_user(self, username: str, password: str, role: str = "researcher") -> dict[str, str]:
        with self.db.new_session() as session:
            existing = session.query(User).filter_by(username=username).first()
            if existing:
                raise DuplicateDocumentError(f"User '{username}' already exists")
            user = User(
                id=f"usr_{uuid.uuid4().hex[:10]}",
                username=username,
                password_hash=hash_password(password),
                role=role,
            )
            session.add(user)
            session.commit()
            self._audit(session, "user.register", actor=username, resource_id=user.id, details={"role": role})
            return {"id": user.id, "username": user.username, "role": user.role}

    def authenticate_user(self, username: str, password: str) -> User | None:
        with self.db.new_session() as session:
            user = session.query(User).filter_by(username=username).first()
            if not user or not verify_password(password, user.password_hash):
                return None
            return user

    # ---------- Ingestion ----------
    def ingest_bytes(
        self,
        filename: str,
        content_bytes: bytes,
        source: str = "upload",
        actor: str = "local-user",
    ) -> dict[str, Any]:
        safe_name = validate_upload(filename, content_bytes, self.settings.max_upload_size_mb)
        content_hash = compute_content_hash(content_bytes)

        with self.db.new_session() as session:
            dup = session.query(Document).filter_by(content_hash=content_hash).first()
            if dup:
                raise DuplicateDocumentError(
                    f"Duplicate document already indexed as '{dup.filename}'",
                    existing_document_id=dup.document_id,
                )

            doc_id = f"doc_{uuid.uuid4().hex[:12]}"
            dest_dir = Path(self.settings.document_storage_dir)
            dest_dir.mkdir(parents=True, exist_ok=True)
            storage_path = dest_dir / f"{doc_id}_{safe_name}"
            storage_path.write_bytes(content_bytes)

            try:
                sections, quality = extract_document_sections(storage_path)
            except Exception:
                storage_path.unlink(missing_ok=True)
                raise

            full_text = "\n\n".join(s.text for s in sections)
            meta = extract_metadata(safe_name, full_text, content_bytes)
            chunks = chunk_sections(
                sections,
                chunk_size=self.settings.chunk_size,
                chunk_overlap=self.settings.chunk_overlap,
            )

            doc = Document(
                document_id=doc_id,
                filename=safe_name,
                storage_path=str(storage_path),
                source=source,
                company_id=meta.company_id,
                company_name=meta.company_name,
                document_type=meta.document_type,
                publication_date=meta.publication_date,
                reporting_period=meta.reporting_period,
                currency=meta.currency,
                content_hash=content_hash,
                page_count=quality["page_count"],
                chunk_count=len(chunks),
                processing_status="indexed",
                license_information=meta.license_information,
                extraction_quality_json=json.dumps(quality),
            )
            session.add(doc)

            vec_ids, vec_texts, vec_metas = [], [], []
            for ch in chunks:
                cid = f"{doc_id}_c{ch.chunk_index}"
                session.add(
                    DocumentChunk(
                        chunk_id=cid,
                        document_id=doc_id,
                        chunk_index=ch.chunk_index,
                        page_number=ch.page_number,
                        section=ch.section[:200],
                        content=ch.content,
                        token_estimate=ch.token_estimate,
                    )
                )
                vec_ids.append(cid)
                vec_texts.append(ch.content)
                vec_metas.append(
                    {
                        "document_id": doc_id,
                        "filename": safe_name,
                        "company_id": meta.company_id,
                        "company_name": meta.company_name,
                        "document_type": meta.document_type,
                        "reporting_period": meta.reporting_period,
                        "currency": meta.currency,
                        "page_number": ch.page_number,
                        "section": ch.section[:200],
                    }
                )
            session.commit()

            self.vector_store.upsert_chunks(vec_ids, vec_texts, vec_metas)
            kg_stats = self.kg.ingest_document(
                text=full_text,
                company_name=meta.company_name,
                company_id=meta.company_id,
                period=meta.reporting_period,
                document_id=doc_id,
                filename=safe_name,
            )
            self._audit(
                session,
                "document.ingest",
                actor=actor,
                resource_id=doc_id,
                details={"filename": safe_name, "chunks": len(chunks), **kg_stats},
            )
            return {
                "document_id": doc_id,
                "filename": safe_name,
                "company_name": meta.company_name,
                "company_id": meta.company_id,
                "reporting_period": meta.reporting_period,
                "chunk_count": len(chunks),
                "page_count": quality["page_count"],
                "processing_status": "indexed",
                "kg_stats": kg_stats,
            }

    def list_documents(self) -> list[Document]:
        with self.db.new_session() as session:
            return session.query(Document).order_by(Document.ingestion_timestamp.desc()).all()

    def get_document(self, document_id: str) -> Document:
        with self.db.new_session() as session:
            doc = session.query(Document).filter_by(document_id=document_id).first()
            if not doc:
                raise NotFoundError(f"Document '{document_id}' not found")
            return doc

    def delete_document(self, document_id: str, actor: str = "local-user") -> dict[str, str]:
        with self.db.new_session() as session:
            doc = session.query(Document).filter_by(document_id=document_id).first()
            if not doc:
                raise NotFoundError(f"Document '{document_id}' not found")
            Path(doc.storage_path).unlink(missing_ok=True)
            session.delete(doc)
            session.commit()
            self.vector_store.delete_document(document_id)
            self.kg.remove_document(document_id)
            self._audit(session, "document.delete", actor=actor, resource_id=document_id)
            return {"status": "deleted", "document_id": document_id}

    # ---------- Research & Search ----------
    def query(self, req: ResearchQueryRequest, actor: str = "local-user") -> ResearchQueryResponse:
        contradictions = self.kg.get_contradictions(company_filter=req.company_filter)
        response = self.rag.run(
            question=req.question,
            top_k=req.top_k,
            retrieval_mode=req.retrieval_mode,
            company_filter=req.company_filter,
            period_filter=req.period_filter,
            document_ids=req.document_ids,
            use_llm=req.use_llm,
            contradictions=contradictions,
        )
        with self.db.new_session() as session:
            session.add(
                ResearchQueryRecord(
                    query_id=response.query_id,
                    question=response.question,
                    answer=response.answer,
                    model_used=response.model_used,
                    retrieval_mode=response.retrieval_mode,
                    grounding_score=response.grounding_score,
                    abstained=1 if response.abstained else 0,
                    latency_ms=response.latency_ms,
                    citations_json=json.dumps([c.model_dump() for c in response.citations]),
                )
            )
            session.commit()
            self._audit(
                session,
                "research.query",
                actor=actor,
                resource_id=response.query_id,
                details={"model": response.model_used, "abstained": response.abstained},
            )
        return response

    def compare_companies(self, req: CompareRequest) -> dict[str, Any]:
        comparisons: list[dict[str, Any]] = []
        for company in req.companies:
            res = self.rag.run(
                question=f"Summarize {req.topic} for {company}",
                top_k=req.top_k_per_company,
                company_filter=company,
                use_llm=False,
                contradictions=self.kg.get_contradictions(company_filter=company),
            )
            comparisons.append(
                {
                    "company": company,
                    "summary": res.answer,
                    "citations": [c.model_dump() for c in res.citations],
                    "contradictions": res.contradictions,
                }
            )
        return {"topic": req.topic, "comparisons": comparisons}

    def history(self, limit: int = 20) -> list[dict[str, Any]]:
        with self.db.new_session() as session:
            rows = (
                session.query(ResearchQueryRecord)
                .order_by(ResearchQueryRecord.created_at.desc())
                .limit(limit)
                .all()
            )
            return [
                {
                    "query_id": r.query_id,
                    "question": r.question,
                    "answer": r.answer,
                    "model_used": r.model_used,
                    "retrieval_mode": r.retrieval_mode,
                    "grounding_score": r.grounding_score,
                    "abstained": bool(r.abstained),
                    "latency_ms": r.latency_ms,
                    "created_at": r.created_at.isoformat(),
                }
                for r in rows
            ]

    def system_info(self) -> dict[str, Any]:
        docs = self.list_documents()
        companies = sorted({d.company_name for d in docs})
        with self.db.new_session() as session:
            query_count = session.query(ResearchQueryRecord).count()
            audit_count = session.query(AuditEvent).count()
        return {
            "app_name": self.settings.app_name,
            "environment": self.settings.app_env,
            "document_count": len(docs),
            "company_count": len(companies),
            "companies": companies,
            "vector_chunk_count": self.vector_store.count(),
            "embedding_provider": self.embedding_provider.name,
            "query_count": query_count,
            "audit_event_count": audit_count,
            "knowledge_graph": self.kg.stats(),
            "obsidian": self.obsidian.status(),
            "max_upload_size_mb": self.settings.max_upload_size_mb,
            "ollama": {
                "base_url": self.settings.ollama_base_url,
                "active_model": self.slm_client.model,
                "available": self.slm_client.is_available(),
            },
            "auth_enabled": self.settings.auth_enabled,
        }

    def sync_obsidian(self, req: ObsidianSyncRequest, actor: str = "local-user") -> dict[str, Any]:
        result = self.obsidian.sync(req)
        with self.db.new_session() as session:
            self._audit(
                session,
                "obsidian.sync",
                actor=actor,
                resource_id=result["note_id"],
                details={"target_path": result["target_path"]},
            )
        return result

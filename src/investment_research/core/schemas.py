"""Shared Pydantic API and domain schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class DocumentSummary(BaseModel):
    document_id: str
    filename: str
    company_id: str
    company_name: str
    document_type: str
    reporting_period: str
    publication_date: str
    currency: str
    content_hash: str
    processing_status: str
    chunk_count: int
    page_count: int
    ingestion_timestamp: datetime


class DocumentDetail(DocumentSummary):
    source: str = "upload"
    license_information: str = "unknown"
    access_classification: str = "internal"
    extraction_quality: dict[str, Any] = Field(default_factory=dict)


class CitationOut(BaseModel):
    citation_id: str
    document_id: str
    document_title: str
    company_name: str
    reporting_period: str
    page_number: int
    section: str
    chunk_id: str
    supporting_passage: str
    score: float
    verified: bool = True


class ResearchQueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)
    company_filter: str | None = None
    period_filter: str | None = None
    document_ids: list[str] | None = None
    top_k: int = Field(default=5, ge=1, le=20)
    use_llm: bool = True
    retrieval_mode: str = Field(default="hybrid", pattern="^(dense|sparse|hybrid)$")


class ResearchQueryResponse(BaseModel):
    query_id: str
    question: str
    answer: str
    abstained: bool
    grounding_score: float
    model_used: str
    retrieval_mode: str
    latency_ms: float
    citations: list[CitationOut]
    contradictions: list[dict[str, Any]] = Field(default_factory=list)
    prompt_injection_warnings: list[str] = Field(default_factory=list)
    disclaimer: str = (
        "Research synthesis only. Not investment advice. Human verification is required."
    )


class CompareRequest(BaseModel):
    companies: list[str] = Field(..., min_length=1, max_length=5)
    topic: str = Field(default="revenue, operating margin, gross margin, risks, and outlook")
    top_k_per_company: int = Field(default=3, ge=1, le=8)


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=1000)
    company_filter: str | None = None
    period_filter: str | None = None
    top_k: int = Field(default=5, ge=1, le=25)


class ObsidianSyncRequest(BaseModel):
    note_type: str = Field(default="research", pattern="^(research|company|evidence)$")
    title: str = Field(..., min_length=2, max_length=200)
    question: str | None = None
    summary: str = Field(..., min_length=1)
    company_name: str | None = None
    company_id: str | None = None
    industry: str | None = None
    citations: list[CitationOut] = Field(default_factory=list)
    contradictions: list[dict[str, Any]] = Field(default_factory=list)
    allow_overwrite: bool = False


class ModelSelectRequest(BaseModel):
    model_name: str = Field(..., min_length=1, max_length=120)


class UserRegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=50)
    password: str = Field(..., min_length=6, max_length=128)
    role: str = Field(default="researcher", pattern="^(admin|researcher|viewer)$")


class LoginRequest(BaseModel):
    username: str
    password: str

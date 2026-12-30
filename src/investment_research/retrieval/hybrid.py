"""Hybrid retrieval combining ChromaDB dense search + BM25 sparse search via RRF."""

from __future__ import annotations

from typing import Any

from investment_research.retrieval.bm25 import bm25_rank
from investment_research.retrieval.vector_store import ChromaVectorStore


class HybridRetriever:
    """Reciprocal Rank Fusion (RRF) hybrid retriever with metadata filtering."""

    def __init__(self, vector_store: ChromaVectorStore, rrf_k: int = 60) -> None:
        self.vector_store = vector_store
        self.rrf_k = rrf_k

    @staticmethod
    def _build_where(
        company_filter: str | None = None,
        period_filter: str | None = None,
        document_ids: list[str] | None = None,
    ) -> dict[str, Any] | None:
        clauses: list[dict[str, Any]] = []
        if company_filter:
            clauses.append({"company_name": company_filter})
        if period_filter:
            clauses.append({"reporting_period": period_filter})
        if document_ids:
            clauses.append({"document_id": {"$in": document_ids}})
        if not clauses:
            return None
        if len(clauses) == 1:
            return clauses[0]
        return {"$and": clauses}

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid",
        company_filter: str | None = None,
        period_filter: str | None = None,
        document_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        where = self._build_where(company_filter, period_filter, document_ids)
        # Fallback case-insensitive company match in Python if exact filter yields empty
        dense_hits = self.vector_store.search(query, top_k=max(top_k * 3, 12), where=where)
        all_docs = self.vector_store.get_all(where=where)

        if company_filter and not all_docs:
            # Retry with substring match on company_name / company_id
            needle = company_filter.lower()
            raw = self.vector_store.get_all()
            all_docs = [
                d
                for d in raw
                if needle in str(d["metadata"].get("company_name", "")).lower()
                or needle in str(d["metadata"].get("company_id", "")).lower()
            ]
            if period_filter:
                all_docs = [
                    d
                    for d in all_docs
                    if str(d["metadata"].get("reporting_period", "")).lower()
                    == period_filter.lower()
                ]
            allowed_ids = {d["chunk_id"] for d in all_docs}
            dense_hits = [
                h for h in self.vector_store.search(query, top_k=30) if h["chunk_id"] in allowed_ids
            ]

        if not all_docs:
            return []

        if mode == "dense":
            out = dense_hits[:top_k]
            for item in out:
                item["score"] = item.get("dense_score", 0.0)
            return out

        sparse_ranked = bm25_rank(query, all_docs)
        if mode == "sparse":
            out = []
            max_s = sparse_ranked[0][1] if sparse_ranked and sparse_ranked[0][1] > 0 else 1.0
            for item, s in sparse_ranked[:top_k]:
                copied = dict(item)
                copied["sparse_score"] = round(s, 4)
                copied["score"] = round(s / max_s, 4)
                out.append(copied)
            return out

        # Hybrid RRF fusion
        by_id: dict[str, dict[str, Any]] = {}
        rrf_scores: dict[str, float] = {}
        dense_map = {h["chunk_id"]: h.get("dense_score", 0.0) for h in dense_hits}
        sparse_map = {item["chunk_id"]: s for item, s in sparse_ranked}

        for rank, hit in enumerate(dense_hits, start=1):
            cid = hit["chunk_id"]
            by_id[cid] = hit
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (self.rrf_k + rank)

        for rank, (hit, s) in enumerate(sparse_ranked[: max(top_k * 3, 12)], start=1):
            if s <= 0:
                continue
            cid = hit["chunk_id"]
            by_id.setdefault(cid, hit)
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (self.rrf_k + rank)

        max_possible = 2.0 / (self.rrf_k + 1)
        fused = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        results: list[dict[str, Any]] = []
        for cid, rrf in fused:
            item = dict(by_id[cid])
            item["dense_score"] = round(dense_map.get(cid, 0.0), 4)
            item["sparse_score"] = round(sparse_map.get(cid, 0.0), 4)
            # Combine normalized RRF with sparse/dense signal for intuitive confidence score
            item["score"] = round(min(1.0, rrf / max_possible), 4)
            results.append(item)
        return results

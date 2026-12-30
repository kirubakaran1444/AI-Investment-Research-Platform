"""LangChain Runnable-orchestrated RAG pipeline with citations and abstention."""

from __future__ import annotations

import time
import uuid
from typing import Any

from langchain_core.runnables import RunnableLambda

from investment_research.citations.verifier import build_citations, verify_answer_citations
from investment_research.core.logging import get_logger
from investment_research.core.schemas import ResearchQueryResponse
from investment_research.retrieval.hybrid import HybridRetriever
from investment_research.security.prompt_guard import delimit_untrusted_passage, scan_for_injection
from investment_research.slm.client import OllamaSLMClient
from investment_research.slm.prompts import build_rag_prompt

logger = get_logger(__name__)


class ResearchRAGPipeline:
    """Composable LangChain Runnable pipeline for grounded financial research."""

    def __init__(
        self,
        retriever: HybridRetriever,
        slm_client: OllamaSLMClient,
        min_similarity_score: float = 0.12,
    ) -> None:
        self.retriever = retriever
        self.slm_client = slm_client
        self.min_similarity_score = min_similarity_score

        # Compose explicit LangChain Runnable chain
        self._chain = (
            RunnableLambda(self._retrieve_step)
            | RunnableLambda(self._guard_and_prompt_step)
            | RunnableLambda(self._generate_and_verify_step)
        )

    def _retrieve_step(self, state: dict[str, Any]) -> dict[str, Any]:
        hits = self.retriever.retrieve(
            query=state["question"],
            top_k=state["top_k"],
            mode=state["retrieval_mode"],
            company_filter=state.get("company_filter"),
            period_filter=state.get("period_filter"),
            document_ids=state.get("document_ids"),
        )
        # Filter out completely irrelevant sparse-only zero-score hits
        filtered = [h for h in hits if h.get("score", 0.0) > 0.0 or h.get("dense_score", 0.0) > 0.0]
        state["hits"] = filtered
        state["citations"] = build_citations(filtered)
        return state

    def _guard_and_prompt_step(self, state: dict[str, Any]) -> dict[str, Any]:
        warnings: list[str] = []
        blocks: list[str] = []
        for cit in state["citations"]:
            hits = scan_for_injection(cit.supporting_passage)
            if hits:
                warnings.append(f"{cit.citation_id} ({cit.document_title}): {','.join(hits)}")
            blocks.append(
                delimit_untrusted_passage(
                    cit.citation_id, cit.document_title, cit.page_number, cit.supporting_passage
                )
            )
        state["prompt_injection_warnings"] = warnings
        state["prompt"] = build_rag_prompt(state["question"], "\n\n".join(blocks))
        return state

    def _generate_and_verify_step(self, state: dict[str, Any]) -> dict[str, Any]:
        citations = state["citations"]
        if not citations:
            state["answer"] = (
                "Insufficient evidence in the indexed documents to answer this question."
            )
            state["model_used"] = "abstention"
            state["abstained"] = True
            state["grounding_score"] = 0.0
            return state

        answer = ""
        model_used = "extractive-fallback"
        if state.get("use_llm", True):
            try:
                answer = self.slm_client.generate(state["prompt"])
                model_used = f"ollama/{self.slm_client.model}"
            except Exception as exc:
                logger.warning("Ollama generation failed (%s); using extractive fallback", exc)
                if not self.slm_client.enable_fallback:
                    raise
                answer = self.slm_client.extractive_fallback(state["question"], citations)
                model_used = "extractive-fallback (ollama-unavailable)"
        else:
            answer = self.slm_client.extractive_fallback(state["question"], citations)

        abstained, grounding_score, verified_cits = verify_answer_citations(
            answer, citations, min_score=self.min_similarity_score
        )
        state["answer"] = answer
        state["model_used"] = model_used
        state["abstained"] = abstained
        state["grounding_score"] = grounding_score
        state["citations"] = verified_cits
        return state

    def run(
        self,
        question: str,
        top_k: int = 5,
        retrieval_mode: str = "hybrid",
        company_filter: str | None = None,
        period_filter: str | None = None,
        document_ids: list[str] | None = None,
        use_llm: bool = True,
        contradictions: list[dict[str, Any]] | None = None,
    ) -> ResearchQueryResponse:
        t0 = time.perf_counter()
        result = self._chain.invoke(
            {
                "question": question,
                "top_k": top_k,
                "retrieval_mode": retrieval_mode,
                "company_filter": company_filter,
                "period_filter": period_filter,
                "document_ids": document_ids,
                "use_llm": use_llm,
            }
        )
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        return ResearchQueryResponse(
            query_id=f"q_{uuid.uuid4().hex[:12]}",
            question=question,
            answer=result["answer"],
            abstained=result["abstained"],
            grounding_score=result["grounding_score"],
            model_used=result["model_used"],
            retrieval_mode=retrieval_mode,
            latency_ms=latency_ms,
            citations=result["citations"],
            contradictions=contradictions or [],
            prompt_injection_warnings=result["prompt_injection_warnings"],
        )

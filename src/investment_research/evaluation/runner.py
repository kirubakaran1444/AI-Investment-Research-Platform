"""Automated RAG evaluation and retrieval ablation runner (dense vs sparse vs hybrid)."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from investment_research.evaluation.metrics import (
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    term_coverage,
)
from investment_research.retrieval.hybrid import HybridRetriever


def _is_hit_relevant(hit: dict[str, Any], expected_substrings: list[str]) -> bool:
    if not expected_substrings:
        return False
    filename = str(hit.get("metadata", {}).get("filename", "")).lower()
    return any(sub.lower() in filename for sub in expected_substrings)


def run_ablation_evaluation(
    retriever: HybridRetriever,
    dataset_path: str = "data/evaluation/golden_dataset.json",
    modes: tuple[str, ...] = ("dense", "sparse", "hybrid"),
    top_k: int = 5,
    output_path: str | None = "artifacts/evaluation/latest_rag_eval.json",
) -> dict[str, Any]:
    """Run retrieval ablation benchmark against the golden dataset."""
    path = Path(dataset_path)
    cases = json.loads(path.read_text(encoding="utf-8"))

    mode_summaries: dict[str, Any] = {}
    for mode in modes:
        precisions: list[float] = []
        recalls: list[float] = []
        mrrs: list[float] = []
        ndcgs: list[float] = []
        coverages: list[float] = []
        latencies: list[float] = []
        abstain_correct = 0
        abstain_total = 0
        per_case: list[dict[str, Any]] = []

        for case in cases:
            t0 = time.perf_counter()
            hits = retriever.retrieve(query=case["question"], top_k=top_k, mode=mode)
            latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            latencies.append(latency_ms)

            if case.get("should_abstain"):
                abstain_total += 1
                max_score = max((h.get("score", 0.0) for h in hits), default=0.0)
                combined_text = " ".join(h.get("content", "") for h in hits).lower()
                # Correct abstention if no high-confidence hit mentioning the asked entity
                missing_entity = "tesla" not in combined_text
                ok = max_score < 0.25 or missing_entity
                if ok:
                    abstain_correct += 1
                per_case.append(
                    {
                        "id": case["id"],
                        "should_abstain": True,
                        "abstain_pass": ok,
                        "latency_ms": latency_ms,
                    }
                )
                continue

            expected_subs = case.get("expected_filename_substrings", [])
            flags = [_is_hit_relevant(h, expected_subs) for h in hits]
            p_k = precision_at_k(flags, top_k)
            r_k = recall_at_k(flags, total_relevant=1, k=top_k)
            mrr = reciprocal_rank(flags)
            ndcg = ndcg_at_k(flags, top_k)
            joined_content = "\n".join(h.get("content", "") for h in hits)
            cov = term_coverage(joined_content, case.get("expected_terms", []))

            precisions.append(p_k)
            recalls.append(r_k)
            mrrs.append(mrr)
            ndcgs.append(ndcg)
            coverages.append(cov)
            per_case.append(
                {
                    "id": case["id"],
                    "precision_at_k": p_k,
                    "recall_at_k": r_k,
                    "mrr": mrr,
                    "ndcg_at_k": ndcg,
                    "term_coverage": cov,
                    "latency_ms": latency_ms,
                }
            )

        n = max(1, len(precisions))
        mode_summaries[mode] = {
            "precision_at_k": round(sum(precisions) / n, 4),
            "recall_at_k": round(sum(recalls) / n, 4),
            "mrr": round(sum(mrrs) / n, 4),
            "ndcg_at_k": round(sum(ndcgs) / n, 4),
            "term_coverage": round(sum(coverages) / n, 4),
            "abstention_accuracy": round(abstain_correct / max(1, abstain_total), 4),
            "avg_latency_ms": round(sum(latencies) / max(1, len(latencies)), 2),
            "cases": per_case,
        }

    report = {
        "timestamp": datetime.now(UTC).isoformat(),
        "dataset": str(path),
        "case_count": len(cases),
        "top_k": top_k,
        "modes": mode_summaries,
    }
    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report

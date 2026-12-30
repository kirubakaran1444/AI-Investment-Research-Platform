"""Deterministic retrieval and grounding evaluation metrics."""

from __future__ import annotations

import math


def precision_at_k(relevant_flags: list[bool], k: int) -> float:
    top = relevant_flags[:k]
    if not top:
        return 0.0
    return round(sum(1 for flag in top if flag) / k, 4)


def recall_at_k(relevant_flags: list[bool], total_relevant: int, k: int) -> float:
    if total_relevant <= 0:
        return 1.0
    hits = sum(1 for flag in relevant_flags[:k] if flag)
    return round(min(1.0, hits / total_relevant), 4)


def reciprocal_rank(relevant_flags: list[bool]) -> float:
    for idx, flag in enumerate(relevant_flags, start=1):
        if flag:
            return round(1.0 / idx, 4)
    return 0.0


def ndcg_at_k(relevant_flags: list[bool], k: int) -> float:
    top = relevant_flags[:k]
    dcg = sum((1.0 / math.log2(i + 2)) for i, rel in enumerate(top) if rel)
    ideal_hits = sum(1 for rel in relevant_flags if rel)
    idcg = sum((1.0 / math.log2(i + 2)) for i in range(min(k, ideal_hits)))
    if idcg == 0.0:
        return 0.0
    return round(dcg / idcg, 4)


def term_coverage(text: str, expected_terms: list[str]) -> float:
    if not expected_terms:
        return 1.0
    lowered = text.lower()
    found = sum(1 for t in expected_terms if t.lower() in lowered)
    return round(found / len(expected_terms), 4)

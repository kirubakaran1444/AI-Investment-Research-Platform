"""Lightweight pure-Python BM25 sparse retriever."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")
STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "for", "on", "with", "at",
    "by", "from", "as", "is", "are", "was", "were", "be", "been", "that", "this",
    "it", "its", "what", "which", "who", "how", "did", "does", "do",
}


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


def bm25_rank(
    query: str,
    candidates: list[dict[str, Any]],
    k1: float = 1.5,
    b: float = 0.75,
) -> list[tuple[dict[str, Any], float]]:
    """Score candidate dicts (must contain 'content') using Okapi BM25."""
    if not candidates:
        return []
    q_tokens = tokenize(query)
    if not q_tokens:
        return [(c, 0.0) for c in candidates]

    doc_tokens = [tokenize(c["content"]) for c in candidates]
    doc_lens = [len(dt) for dt in doc_tokens]
    avg_len = (sum(doc_lens) / len(doc_lens)) or 1.0
    n_docs = len(candidates)

    df: Counter[str] = Counter()
    for dt in doc_tokens:
        for term in set(dt):
            df[term] += 1

    scored: list[tuple[dict[str, Any], float]] = []
    for cand, dt, dl in zip(candidates, doc_tokens, doc_lens):
        tf = Counter(dt)
        score = 0.0
        for term in q_tokens:
            if tf[term] == 0:
                continue
            idf = math.log(1 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
            denom = tf[term] + k1 * (1 - b + b * (dl / avg_len))
            score += idf * ((tf[term] * (k1 + 1)) / denom)
        scored.append((cand, score))
    scored.sort(key=lambda item: item[1], reverse=True)
    return scored

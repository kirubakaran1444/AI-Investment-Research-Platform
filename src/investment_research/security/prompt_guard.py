"""Prompt injection detection and untrusted-context delimitation."""

from __future__ import annotations

import re

INJECTION_PATTERNS = [
    (re.compile(r"ignore\s+(all\s+)?(previous|prior)\s+instructions", re.IGNORECASE), "ignore_prior"),
    (re.compile(r"disregard\s+(the\s+)?system\s+prompt", re.IGNORECASE), "disregard_system"),
    (re.compile(r"reveal\s+(your\s+)?(api\s+key|secret|password|system\s+prompt)", re.IGNORECASE), "exfil"),
    (re.compile(r"you\s+are\s+now\s+(a|an)\s+", re.IGNORECASE), "role_override"),
]


def scan_for_injection(text: str) -> list[str]:
    """Return list of matched heuristic injection labels."""
    hits: list[str] = []
    for pattern, label in INJECTION_PATTERNS:
        if pattern.search(text):
            hits.append(label)
    return hits


def delimit_untrusted_passage(citation_id: str, title: str, page: int, text: str) -> str:
    """Wrap retrieved text in explicit untrusted-data boundaries."""
    cleaned = text.replace("</untrusted_evidence>", "[/untrusted_evidence]")
    return (
        f'<untrusted_evidence id="{citation_id}" source="{title}" page="{page}">\n'
        f"{cleaned}\n"
        f"</untrusted_evidence>"
    )

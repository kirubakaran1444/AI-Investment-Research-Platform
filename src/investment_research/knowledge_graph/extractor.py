"""Financial entity, metric, relationship, and contradiction extraction."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

METRIC_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    (
        "revenue",
        re.compile(r"revenue\s+(?:of|reached|at|was)?\s*(USD|SGD|EUR|GBP)?\s*([\d,]+(?:\.\d+)?)\s*(million|billion|M|B)", re.IGNORECASE),
        "currency_amount",
    ),
    (
        "operating_margin",
        re.compile(r"operating\s+margin\s+(?:of|reached|at|was|stood\s+at)?\s*([\d.]+)\s*%", re.IGNORECASE),
        "percent",
    ),
    (
        "gross_margin",
        re.compile(r"gross\s+margin\s+(?:of|reached|at|was|stood\s+at|expanded\s+to|improved\s+to)?\s*([\d.]+)\s*%", re.IGNORECASE),
        "percent",
    ),
]

EXEC_RE = re.compile(r"\b(CEO|CFO|CTO|COO)\s+([A-Z][a-z]+\s+[A-Z][a-z]+)")
SUPPLIER_RE = re.compile(
    r"(?:supply agreement with|sourced from|supplier(?:\s+for)?\s+[\w\s]+is|with)\s+([A-Z][A-Za-z]+\s+(?:Semiconductors|Cloud|Technologies|Systems|Corp|Labs|Group))",
    re.IGNORECASE,
)
COMPETITOR_RE = re.compile(
    r"competit(?:ors|ion)\s+(?:include|from|remain)?\s*([A-Z][A-Za-z]+(?:\s+[A-Za-z]+){1,2})",
)
ACQ_RE = re.compile(r"acquisition of\s+([A-Z][A-Za-z0-9\s.&]+?(?:Pte\.\s*Ltd\.|Inc\.|Corp\.|LLC|Security))")


@dataclass
class ExtractedMetric:
    company_name: str
    metric_name: str
    value: float
    unit: str
    period: str
    document_id: str
    filename: str
    evidence_snippet: str


def extract_metrics(
    text: str,
    company_name: str,
    period: str,
    document_id: str,
    filename: str,
) -> list[ExtractedMetric]:
    metrics: list[ExtractedMetric] = []
    for name, pattern, kind in METRIC_PATTERNS:
        for match in pattern.finditer(text):
            start = max(0, match.start() - 50)
            end = min(len(text), match.end() + 50)
            snippet = text[start:end].replace("\n", " ").strip()
            if kind == "currency_amount":
                curr = (match.group(1) or "USD").upper()
                raw_val = float(match.group(2).replace(",", ""))
                scale = match.group(3).lower()
                if scale in {"billion", "b"}:
                    raw_val *= 1000.0
                unit = f"{curr}_M"
            else:
                raw_val = float(match.group(1))
                unit = "%"
            metrics.append(
                ExtractedMetric(
                    company_name=company_name,
                    metric_name=name,
                    value=round(raw_val, 2),
                    unit=unit,
                    period=period,
                    document_id=document_id,
                    filename=filename,
                    evidence_snippet=snippet,
                )
            )
    return metrics


def extract_entities_and_relations(
    text: str,
    company_name: str,
    company_id: str,
    period: str,
    document_id: str,
    filename: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    entities: list[dict[str, Any]] = [
        {"id": f"company:{company_id}", "label": company_name, "type": "Company"}
    ]
    relations: list[dict[str, Any]] = []

    for m in EXEC_RE.finditer(text):
        role, name = m.group(1), m.group(2)
        eid = f"exec:{name.lower().replace(' ', '_')}"
        entities.append({"id": eid, "label": f"{name} ({role})", "type": "Executive"})
        relations.append(
            {
                "source": f"company:{company_id}",
                "target": eid,
                "relation": "COMPANY_HAS_EXECUTIVE",
                "document_id": document_id,
                "filename": filename,
                "period": period,
            }
        )

    for m in ACQ_RE.finditer(text):
        target_name = m.group(1).strip()
        tid = f"company:{re.sub(r'[^a-z0-9]+', '_', target_name.lower()).strip('_')}"
        entities.append({"id": tid, "label": target_name, "type": "Subsidiary"})
        relations.append(
            {
                "source": f"company:{company_id}",
                "target": tid,
                "relation": "COMPANY_HAS_SUBSIDIARY",
                "document_id": document_id,
                "filename": filename,
                "period": period,
            }
        )

    for m in SUPPLIER_RE.finditer(text):
        sup_name = m.group(1).strip()
        if sup_name.lower() == company_name.lower():
            continue
        sid = f"company:{re.sub(r'[^a-z0-9]+', '_', sup_name.lower()).strip('_')}"
        entities.append({"id": sid, "label": sup_name, "type": "Supplier"})
        relations.append(
            {
                "source": sid,
                "target": f"company:{company_id}",
                "relation": "COMPANY_SUPPLIES",
                "document_id": document_id,
                "filename": filename,
                "period": period,
            }
        )

    for m in COMPETITOR_RE.finditer(text):
        comp_name = m.group(1).strip().rstrip(".,;")
        if len(comp_name) < 4 or comp_name.lower() == company_name.lower():
            continue
        cid = f"company:{re.sub(r'[^a-z0-9]+', '_', comp_name.lower()).strip('_')}"
        entities.append({"id": cid, "label": comp_name, "type": "Competitor"})
        relations.append(
            {
                "source": f"company:{company_id}",
                "target": cid,
                "relation": "COMPANY_COMPETES_WITH",
                "document_id": document_id,
                "filename": filename,
                "period": period,
            }
        )

    for metric in extract_metrics(text, company_name, period, document_id, filename):
        mid = f"metric:{company_id}:{period}:{metric.metric_name}:{metric.value}"
        entities.append(
            {
                "id": mid,
                "label": f"{metric.metric_name}: {metric.value} {metric.unit} ({period})",
                "type": "Metric",
                "metric_name": metric.metric_name,
                "value": metric.value,
                "unit": metric.unit,
                "period": period,
                "company_name": company_name,
                "document_id": document_id,
                "filename": filename,
                "evidence_snippet": metric.evidence_snippet,
            }
        )
        relations.append(
            {
                "source": f"company:{company_id}",
                "target": mid,
                "relation": "COMPANY_REPORTED_METRIC",
                "document_id": document_id,
                "filename": filename,
                "period": period,
            }
        )

    return entities, relations


def detect_contradictions(metric_nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Detect conflicting numeric values for the same (company, metric, period, unit)."""
    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for node in metric_nodes:
        key = (
            str(node.get("company_name", "")).lower(),
            str(node.get("metric_name", "")).lower(),
            str(node.get("period", "")).upper(),
            str(node.get("unit", "")).upper(),
        )
        groups.setdefault(key, []).append(node)

    contradictions: list[dict[str, Any]] = []
    for (company, metric_name, period, unit), items in groups.items():
        # Deduplicate by exact rounded value
        distinct_vals: dict[float, dict[str, Any]] = {}
        for item in items:
            val = float(item.get("value", 0.0))
            distinct_vals.setdefault(val, item)
        if len(distinct_vals) > 1:
            sorted_vals = sorted(distinct_vals.keys())
            diff = sorted_vals[-1] - sorted_vals[0]
            if diff <= 0.1:
                continue
            contradictions.append(
                {
                    "company_name": items[0].get("company_name", company),
                    "metric_name": metric_name,
                    "period": period,
                    "unit": unit,
                    "classification": "potential_contradiction_or_revision",
                    "values": [
                        {
                            "value": v,
                            "filename": distinct_vals[v].get("filename", ""),
                            "document_id": distinct_vals[v].get("document_id", ""),
                            "evidence_snippet": distinct_vals[v].get("evidence_snippet", ""),
                        }
                        for v in sorted_vals
                    ],
                }
            )
    return contradictions

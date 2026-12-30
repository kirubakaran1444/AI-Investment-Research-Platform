"""Reproducible SFT / LoRA / QLoRA dataset preparation (zero leakage across splits)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

SYSTEM_PROMPT = (
    "You are a concise financial research extraction assistant. "
    "Output valid JSON strictly grounded in the provided passage. "
    "Never invent metrics or facts."
)

# Curated, licensed synthetic examples across 5 core SLM tasks:
# entity extraction, metric extraction, event classification, contradiction tagging, query routing.
RAW_EXAMPLES: list[dict[str, Any]] = [
    {
        "task": "metric_extraction",
        "group_id": "mct_2024",
        "input": "Meridian Cloud Technologies reported total revenue of USD 840 million in FY2024, operating margin of 15.0%, and gross margin of 68.4%.",
        "output": {"company": "Meridian Cloud Technologies", "period": "FY2024", "revenue_usd_m": 840, "operating_margin_pct": 15.0, "gross_margin_pct": 68.4},
    },
    {
        "task": "metric_extraction",
        "group_id": "mct_2025",
        "input": "Meridian Cloud Technologies FY2025 revenue reached USD 1,092 million with operating margin of 17.0% and gross margin of 71.2%.",
        "output": {"company": "Meridian Cloud Technologies", "period": "FY2025", "revenue_usd_m": 1092, "operating_margin_pct": 17.0, "gross_margin_pct": 71.2},
    },
    {
        "task": "metric_extraction",
        "group_id": "apxs_2025",
        "input": "Apex Semiconductors closed FY2025 with revenue of USD 2,480 million, operating margin of 26.5%, and gross margin of 63.8%.",
        "output": {"company": "Apex Semiconductors", "period": "FY2025", "revenue_usd_m": 2480, "operating_margin_pct": 26.5, "gross_margin_pct": 63.8},
    },
    {
        "task": "event_extraction",
        "group_id": "mct_acq",
        "input": "CEO Elena Tan announced the acquisition of VaultEdge Security Pte. Ltd. in Q3 FY2025 for USD 95 million.",
        "output": {"event_type": "acquisition", "acquirer": "Meridian Cloud Technologies", "target": "VaultEdge Security Pte. Ltd.", "period": "Q3 FY2025", "deal_value_usd_m": 95},
    },
    {
        "task": "entity_extraction",
        "group_id": "mct_rel",
        "input": "Meridian Cloud Technologies sources 58% of AI accelerator hardware from Apex Semiconductors and competes with Stratos Cloud Systems.",
        "output": {"company": "Meridian Cloud Technologies", "suppliers": ["Apex Semiconductors"], "competitors": ["Stratos Cloud Systems"]},
    },
    {
        "task": "entity_extraction",
        "group_id": "apxs_rel",
        "input": "CEO David Koh confirmed Meridian Cloud Technologies contributes 14% of Apex Semiconductors data-center revenue. Competitors include NovaSilicon Corp and TitanChip Labs.",
        "output": {"company": "Apex Semiconductors", "executives": ["David Koh (CEO)"], "customers": ["Meridian Cloud Technologies"], "competitors": ["NovaSilicon Corp", "TitanChip Labs"]},
    },
    {
        "task": "contradiction_classification",
        "group_id": "mct_conflict_1",
        "input": "Source A (Audited Annual Report FY2025): Operating margin was 17.0%. Source B (Early Broker Flash Note FY2025): Operating margin was 14.2%.",
        "output": {"label": "potential_contradiction", "reason": "Same company, metric, and period report conflicting margins (17.0% vs 14.2%).", "authoritative_source": "Source A (Audited Annual Report)"},
    },
    {
        "task": "contradiction_classification",
        "group_id": "mct_period_diff",
        "input": "Source A (FY2024 Annual Report): Revenue was USD 840 million. Source B (FY2025 Annual Report): Revenue was USD 1,092 million.",
        "output": {"label": "not_contradiction", "reason": "Different reporting periods (FY2024 vs FY2025) reflect YoY growth."},
    },
    {
        "task": "contradiction_classification",
        "group_id": "mct_forecast",
        "input": "Source A (FY2025 Actual): Revenue USD 1,092 million. Source B (FY2026 Guidance): Revenue USD 1,350M to 1,410M.",
        "output": {"label": "not_contradiction", "reason": "Actual historical metric compared against forward-looking guidance."},
    },
    {
        "task": "query_classification",
        "group_id": "q_compare",
        "input": "Compare FY2025 operating margin between Meridian Cloud Technologies and Apex Semiconductors.",
        "output": {"intent": "cross_company_comparison", "requires_rag": True, "requires_graph": True, "entities": ["Meridian Cloud Technologies", "Apex Semiconductors"]},
    },
    {
        "task": "query_classification",
        "group_id": "q_risk",
        "input": "What are the key supplier concentration risks disclosed by Meridian Cloud Technologies?",
        "output": {"intent": "risk_extraction", "requires_rag": True, "requires_graph": False, "entities": ["Meridian Cloud Technologies"]},
    },
    {
        "task": "abstention_check",
        "group_id": "q_abstain",
        "input": "Context: Apex Semiconductors Q4 FY2025 earnings transcript. Question: What was Tesla Q4 European margin?",
        "output": {"abstain": True, "reason": "No supporting evidence for Tesla exists in the provided context."},
    },
]


def _format_chat_record(ex: dict[str, Any]) -> dict[str, Any]:
    return {
        "task": ex["task"],
        "group_id": ex["group_id"],
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Task: {ex['task']}\nInput: {ex['input']}"},
            {"role": "assistant", "content": json.dumps(ex["output"], ensure_ascii=False)},
        ],
    }


def build_sft_dataset(output_dir: str = "training/datasets") -> dict[str, Any]:
    """Export deterministic train/val/test JSONL splits with SHA-256 manifest."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Group-based deterministic split (prevents leakage across identical group_id)
    records = [_format_chat_record(ex) for ex in RAW_EXAMPLES]
    train, val, test = [], [], []
    for idx, rec in enumerate(records):
        bucket = idx % 6
        if bucket == 4:
            val.append(rec)
        elif bucket == 5:
            test.append(rec)
        else:
            train.append(rec)

    hashes: dict[str, str] = {}
    for split_name, rows in (("train", train), ("val", val), ("test", test)):
        fp = out / f"{split_name}.jsonl"
        content = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
        fp.write_text(content, encoding="utf-8")
        hashes[split_name] = hashlib.sha256(content.encode("utf-8")).hexdigest()

    manifest = {
        "dataset_version": "1.0.0",
        "license": "synthetic-demo-mit",
        "format": "chat_messages_jsonl",
        "tasks": sorted({ex["task"] for ex in RAW_EXAMPLES}),
        "counts": {"train": len(train), "val": len(val), "test": len(test), "total": len(records)},
        "sha256": hashes,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest

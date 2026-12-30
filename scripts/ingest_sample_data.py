"""Ingest all synthetic sample financial documents into SQLite, ChromaDB, and KG."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from investment_research.config.settings import get_settings
from investment_research.core.exceptions import DuplicateDocumentError
from investment_research.services.research_service import ResearchService


def main() -> None:
    settings = get_settings()
    service = ResearchService(settings)
    sample_dir = Path(settings.sample_data_dir)
    files = sorted(
        p for p in sample_dir.iterdir() if p.is_file() and p.suffix.lower() in {".pdf", ".md", ".txt", ".csv"}
    )
    if not files:
        print(f"No sample files found in {sample_dir}")
        return
    for path in files:
        try:
            res = service.ingest_bytes(
                filename=path.name,
                content_bytes=path.read_bytes(),
                source="sample",
                actor="ingest-script",
            )
            print(
                f"[INDEXED] {res['filename']} -> {res['document_id']} "
                f"({res['chunk_count']} chunks, {res['kg_stats']['entities_added']} entities)"
            )
        except DuplicateDocumentError as exc:
            print(f"[SKIPPED DUPLICATE] {path.name}: {exc.message}")

    info = service.system_info()
    print(
        f"\nSummary: {info['document_count']} docs | {info['vector_chunk_count']} vectors | "
        f"{info['knowledge_graph']['node_count']} KG nodes | "
        f"{info['knowledge_graph']['contradiction_count']} contradictions"
    )


if __name__ == "__main__":
    main()

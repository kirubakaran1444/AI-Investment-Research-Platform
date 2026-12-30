"""Idempotent, conflict-safe Obsidian Second Brain vault manager."""

from __future__ import annotations

import hashlib
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from investment_research.core.exceptions import VaultConflictError
from investment_research.core.schemas import ObsidianSyncRequest
from investment_research.security.file_validation import ensure_within_directory

SLUG_RE = re.compile(r"[^a-z0-9]+")
FOLDER_MAP = {
    "company": "01-Companies",
    "research": "03-Research-Reports",
    "evidence": "07-Evidence",
}


def _slugify(value: str) -> str:
    return SLUG_RE.sub("-", value.lower()).strip("-")[:80] or "note"


class ObsidianVaultManager:
    """Safely renders, previews, and synchronizes Markdown notes into an Obsidian vault."""

    def __init__(self, vault_path: str) -> None:
        self.vault_path = Path(vault_path)
        self.vault_path.mkdir(parents=True, exist_ok=True)
        for folder in (
            "00-Inbox",
            "01-Companies",
            "02-Industries",
            "03-Research-Reports",
            "04-Earnings-Calls",
            "05-Financial-Statements",
            "06-Investment-Theses",
            "07-Evidence",
            "08-Events",
            "09-Concepts",
            "10-Templates",
            "99-Archive",
        ):
            (self.vault_path / folder).mkdir(parents=True, exist_ok=True)

    def _target_path(self, req: ObsidianSyncRequest) -> Path:
        folder = FOLDER_MAP.get(req.note_type, "03-Research-Reports")
        filename = f"{_slugify(req.title)}.md"
        candidate = self.vault_path / folder / filename
        return ensure_within_directory(self.vault_path, candidate)

    def render_markdown(self, req: ObsidianSyncRequest) -> tuple[str, Path, str]:
        target = self._target_path(req)
        note_id = hashlib.sha256(f"{req.note_type}:{req.title.lower()}".encode()).hexdigest()[:12]
        today = datetime.now(UTC).strftime("%Y-%m-%d")

        frontmatter = {
            "note_id": note_id,
            "type": req.note_type,
            "title": req.title,
            "company": req.company_name or "",
            "company_id": req.company_id or "",
            "date": today,
            "generated_by": "ai-investment-research-synthesis",
            "tags": ["investment-research", req.note_type, "ai-synthesized"],
        }
        fm_yaml = yaml.safe_dump(frontmatter, sort_keys=False).strip()

        lines = [f"---\n{fm_yaml}\n---", "", f"# {req.title}", ""]
        if req.company_name:
            lines.append(f"**Related Company:** [[{req.company_name}]]")
            lines.append("")
        if req.question:
            lines.extend(["## Research Question", req.question, ""])
        lines.extend(["## Synthesis", req.summary, ""])

        if req.citations:
            lines.append("## Supporting Evidence & Citations")
            for cit in req.citations:
                lines.append(
                    f"- **[{cit.citation_id}]** `{cit.document_title}` "
                    f"(Period: {cit.reporting_period}, Page {cit.page_number}, Section: {cit.section}, "
                    f"Score: {cit.score:.3f})"
                )
                lines.append(f"  > {cit.supporting_passage[:300].replace(chr(10), ' ')}")
            lines.append("")

        if req.contradictions:
            lines.append("## Detected Contradictions & Caveats")
            for c in req.contradictions:
                vals = ", ".join(
                    f"{v['value']} {c['unit']} ({v['filename']})" for v in c.get("values", [])
                )
                lines.append(f"- **{c['company_name']} — {c['metric_name']} ({c['period']}):** {vals}")
            lines.append("")

        lines.extend(
            [
                "---",
                "*Generated for research synthesis only. Not investment advice. Verify against primary filings.*",
            ]
        )
        return "\n".join(lines), target, note_id

    def preview(self, req: ObsidianSyncRequest) -> dict[str, Any]:
        markdown, target, note_id = self.render_markdown(req)
        exists = target.exists()
        user_authored = False
        if exists:
            existing_text = target.read_text(encoding="utf-8", errors="replace")
            user_authored = "generated_by: ai-investment-research-synthesis" not in existing_text
        return {
            "note_id": note_id,
            "target_path": str(target.relative_to(self.vault_path)),
            "exists": exists,
            "conflict_user_authored": user_authored,
            "markdown": markdown,
        }

    def sync(self, req: ObsidianSyncRequest) -> dict[str, Any]:
        markdown, target, note_id = self.render_markdown(req)
        if target.exists():
            existing_text = target.read_text(encoding="utf-8", errors="replace")
            is_generated = "generated_by: ai-investment-research-synthesis" in existing_text
            if not is_generated and not req.allow_overwrite:
                raise VaultConflictError(
                    f"Refusing to overwrite user-authored note '{target.name}'. "
                    "Set allow_overwrite=true to replace."
                )
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(markdown, encoding="utf-8")
        return {
            "status": "synced",
            "note_id": note_id,
            "target_path": str(target.relative_to(self.vault_path)),
            "bytes_written": len(markdown.encode("utf-8")),
        }

    def list_notes(self) -> list[dict[str, Any]]:
        notes: list[dict[str, Any]] = []
        for path in sorted(self.vault_path.rglob("*.md")):
            rel = path.relative_to(self.vault_path)
            stat = path.stat()
            notes.append(
                {
                    "path": str(rel).replace("\\", "/"),
                    "folder": rel.parts[0] if len(rel.parts) > 1 else "",
                    "name": path.stem,
                    "size_bytes": stat.st_size,
                }
            )
        return notes

    def status(self) -> dict[str, Any]:
        notes = self.list_notes()
        return {
            "vault_path": str(self.vault_path),
            "exists": self.vault_path.exists(),
            "note_count": len(notes),
            "folders": sorted({p.name for p in self.vault_path.iterdir() if p.is_dir()}),
        }

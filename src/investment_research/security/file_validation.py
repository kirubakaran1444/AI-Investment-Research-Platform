"""Upload validation and path traversal prevention."""

from __future__ import annotations

import re
from pathlib import Path

from investment_research.core.exceptions import ValidationError

ALLOWED_EXTENSIONS = {".pdf", ".md", ".txt", ".csv"}
SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_filename(filename: str) -> str:
    """Strip directory components and unsafe characters."""
    name = Path(filename).name.strip()
    if not name or name in {".", ".."}:
        raise ValidationError("Invalid filename")
    name = SAFE_NAME_RE.sub("_", name)
    return name[:180]


def validate_upload(filename: str, content_bytes: bytes, max_size_mb: int = 25) -> str:
    """Validate file extension and size; return sanitized filename."""
    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValidationError(
            f"Unsupported file type '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}"
        )
    if not content_bytes:
        raise ValidationError("Uploaded file is empty")
    max_bytes = max_size_mb * 1024 * 1024
    if len(content_bytes) > max_bytes:
        raise ValidationError(f"File exceeds maximum allowed size of {max_size_mb} MB")
    return safe_name


def ensure_within_directory(base_dir: Path, target_path: Path) -> Path:
    """Prevent path traversal outside a permitted root directory."""
    resolved_base = base_dir.resolve()
    resolved_target = target_path.resolve()
    if resolved_target != resolved_base and resolved_base not in resolved_target.parents:
        raise ValidationError("Path traversal detected: target escapes permitted directory")
    return resolved_target

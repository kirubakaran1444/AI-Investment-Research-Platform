"""Financial document metadata extraction and hashing."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

COMPANY_RE = re.compile(r"^Company:\s*(.+)$", re.MULTILINE | re.IGNORECASE)
TICKER_RE = re.compile(r"^Ticker:\s*([A-Z0-9.\-]+)$", re.MULTILINE | re.IGNORECASE)
DOCTYPE_RE = re.compile(r"^Document Type:\s*(.+)$", re.MULTILINE | re.IGNORECASE)
PERIOD_RE = re.compile(r"^Reporting Period:\s*(.+)$", re.MULTILINE | re.IGNORECASE)
PUBDATE_RE = re.compile(r"^Publication Date:\s*(\d{4}-\d{2}-\d{2})$", re.MULTILINE | re.IGNORECASE)
CURRENCY_RE = re.compile(r"^Currency:\s*([A-Z]{3})$", re.MULTILINE | re.IGNORECASE)
LICENSE_RE = re.compile(r"^License:\s*(.+)$", re.MULTILINE | re.IGNORECASE)
FALLBACK_PERIOD_RE = re.compile(r"\b(Q[1-4]\s*FY\d{4}|FY\d{4}|20\d{2})\b", re.IGNORECASE)


@dataclass
class ExtractedMetadata:
    company_id: str
    company_name: str
    document_type: str
    reporting_period: str
    publication_date: str
    currency: str
    license_information: str
    content_hash: str


def compute_content_hash(content_bytes: bytes) -> str:
    return hashlib.sha256(content_bytes).hexdigest()


def extract_metadata(filename: str, full_text: str, content_bytes: bytes) -> ExtractedMetadata:
    header = full_text[:2000]

    def _find(pattern: re.Pattern[str], default: str = "") -> str:
        match = pattern.search(header)
        return match.group(1).strip() if match else default

    company_name = _find(COMPANY_RE) or filename.rsplit(".", 1)[0].replace("_", " ").title()
    company_id = _find(TICKER_RE) or re.sub(r"[^A-Z0-9]", "", company_name.upper())[:8] or "UNKNOWN"
    document_type = _find(DOCTYPE_RE, "research_report").lower().replace(" ", "_")
    reporting_period = _find(PERIOD_RE)
    if not reporting_period:
        m = FALLBACK_PERIOD_RE.search(full_text)
        reporting_period = m.group(1).upper().replace(" ", "") if m else "UNSPECIFIED"
    publication_date = _find(PUBDATE_RE)
    currency = _find(CURRENCY_RE, "USD").upper()
    license_info = _find(LICENSE_RE, "unspecified")

    return ExtractedMetadata(
        company_id=company_id,
        company_name=company_name,
        document_type=document_type,
        reporting_period=reporting_period,
        publication_date=publication_date,
        currency=currency,
        license_information=license_info,
        content_hash=compute_content_hash(content_bytes),
    )

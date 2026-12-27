"""ARHA - Privacy Shield (Local PII Auto-Redaction).

Masks sensitive Indian & global personally identifiable information (PII)
locally via Regex before text is transmitted to external LLM APIs.
"""

import re


PII_PATTERNS = [
    # Indian Aadhaar Number (12 digits with optional spaces/hyphens)
    (re.compile(r"\b[2-9]{1}[0-9]{3}[\s-]?[0-9]{4}[\s-]?[0-9]{4}\b"), "[REDACTED_AADHAAR]"),
    # Indian PAN Card (e.g., ABCDE1234F)
    (re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]{1}\b"), "[REDACTED_PAN]"),
    # Email Addresses
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    # Indian & International Phone Numbers
    (re.compile(r"(?:\+91[\s-]?)?[6-9]\d{9}\b"), "[REDACTED_PHONE]"),
    # Credit / Debit Card Numbers (13 to 16 digits)
    (re.compile(r"\b(?:\d{4}[\s-]?){3}\d{1,4}\b"), "[REDACTED_CARD]"),
]


def redact_pii(text: str, enabled: bool = True) -> tuple[str, dict[str, int]]:
    """
    Scan and mask sensitive PII locally.
    Returns (cleaned_text, stats_dict).
    """
    if not enabled or not text:
        return text, {}

    cleaned = text
    stats: dict[str, int] = {}

    for pattern, replacement in PII_PATTERNS:
        matches = pattern.findall(cleaned)
        if matches:
            stats[replacement] = stats.get(replacement, 0) + len(matches)
            cleaned = pattern.sub(replacement, cleaned)

    return cleaned, stats

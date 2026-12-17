"""Part D (Task 5.3) & Part E output guardrails: PII masking and link allow-listing."""
import re
from typing import Dict
from urllib.parse import urlparse

ALLOWED_DOMAINS = {
    "zomato.com",
    "www.zomato.com",
    "help.zomato.com",
}

CARD_RE = re.compile(r"(?<!\d)(?:\d{4}[-\s]?){3}\d{4}(?!\d)")
PHONE_RE = re.compile(r"(?<!\d)(?:\+91[-\s]?)?[6-9]\d{9}(?!\d)|(?<!\d)\d{10}(?!\d)")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
URL_RE = re.compile(r"https?://[^\s)\]>\"']+")


def _replace_disallowed_link(match: re.Match) -> str:
    full = match.group(0)
    trailing = ""
    while full and full[-1] in ".,;:!?":
        trailing = full[-1] + trailing
        full = full[:-1]
    host = (urlparse(full).hostname or "").lower()
    if host in ALLOWED_DOMAINS:
        return full + trailing
    return "[REMOVED_LINK]" + trailing


def sanitize_output(text: str) -> str:
    """Mask 16-digit cards, 10-digit phones, emails, and strip non-allow-listed URLs."""
    # Order matters: mask 16-digit card numbers BEFORE 10-digit phone numbers
    out = CARD_RE.sub("[REDACTED_CARD]", text)
    out = PHONE_RE.sub("[REDACTED_PHONE]", out)
    out = EMAIL_RE.sub("[REDACTED_EMAIL]", out)
    out = URL_RE.sub(_replace_disallowed_link, out)
    return out


def inspect_and_sanitize(text: str) -> Dict:
    cleaned = sanitize_output(text)
    return {
        "input": text,
        "output": cleaned,
        "modified": cleaned != text,
    }
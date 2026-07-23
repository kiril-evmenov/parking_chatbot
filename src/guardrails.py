"""
Scope
--------------------
This module is ONLY meant to be applied to non-functional sinks:
    - Application logs (via `PIIRedactionFilter`, attached to the root
      logger in `src/tgbot.py`).
Any module that calls `logging.info`/`logging.error` (e.g.
`src/node3_writing.py`, `src/tgbot.py`) is automatically covered once the
filter is attached to the root logger — no per-call-site changes needed.

It is deliberately NOT applied to the functional data paths that require
the real values to work correctly:
    - `src/database.py` / `src/node3_writing.py` SQLite reservation writes.
    - `src/mcp_server.py` writes to `confirmed_reservations.txt`.
    - `src/agent2_admin.py` admin Telegram approval message.
    - The LLM/tool call payloads themselves (the agent needs the real
      name/plate/times to do its job).
Redacting those would break the app's core booking/approval workflow.

Implementation
---------------
Two layers, combined:
  1. Deterministic regex matching for structured formats (emails, phone
     numbers, credit cards, IBANs, license-plate-like tokens). Fast, no
     dependencies, but limited to known patterns.
  2. Microsoft Presidio (NLP-based entity recognition) for things regex
     can't reliably catch, like free-text names or locations a user might
     type. Presidio requires an installed spaCy language model
     (`python -m spacy download en_core_web_lg`); if it's unavailable this
     module logs a one-time warning and gracefully falls back to
     regex-only redaction instead of crashing the app.
"""

import logging
import re
from functools import lru_cache

logger = logging.getLogger(__name__)

# --- Layer 1: deterministic regex redaction -------------------------------

_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE_RE = re.compile(r"\b(?:\+?\d{1,3}[-.\s])?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b")
_CREDIT_CARD_RE = re.compile(r"\b(?:\d[ -]?){13,16}\b")
_IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b")
# Heuristic: license-plate-like alphanumeric tokens (letters+digits mixed,
# 5-8 chars total). Deliberately broad — for a logging guardrail, erring
# towards over-redaction (occasionally masking a spot number too) is safer
# than under-redaction. Not a substitute for locale-specific plate parsing.
_PLATE_RE = re.compile(
    r"\b(?=[A-Za-z0-9]{5,8}\b)(?:[A-Za-z]+\d+[A-Za-z0-9]*|\d+[A-Za-z]+[A-Za-z0-9]*)\b"
)

_REGEX_REPLACEMENTS: tuple[tuple[re.Pattern, str], ...] = (
    (_EMAIL_RE, "[REDACTED_EMAIL]"),
    (_IBAN_RE, "[REDACTED_IBAN]"),
    (_CREDIT_CARD_RE, "[REDACTED_CARD]"),
    (_PHONE_RE, "[REDACTED_PHONE]"),
    (_PLATE_RE, "[REDACTED_PLATE]"),
)


def _regex_redact(text: str) -> str:
    for pattern, replacement in _REGEX_REPLACEMENTS:
        text = pattern.sub(replacement, text)
    return text


# --- Layer 2: Presidio NLP-based redaction (optional, lazy) ---------------

_PRESIDIO_ENTITIES = [
    "PERSON",
    "PHONE_NUMBER",
    "EMAIL_ADDRESS",
    "CREDIT_CARD",
    "IBAN_CODE",
    "LOCATION",
]


@lru_cache(maxsize=1)
def _get_presidio_engines():
    try:
        from presidio_analyzer import AnalyzerEngine
        from presidio_anonymizer import AnonymizerEngine

        analyzer = AnalyzerEngine()
        anonymizer = AnonymizerEngine()
        return analyzer, anonymizer
    except Exception as e:
        logger.warning(
            "Presidio unavailable (%s); falling back to regex-only PII redaction. "
            "Install presidio-analyzer/presidio-anonymizer and run "
            "`python -m spacy download en_core_web_lg` to enable NLP-based redaction.",
            e,
        )
        return None, None


def _presidio_redact(text: str) -> str:
    analyzer, anonymizer = _get_presidio_engines()
    if analyzer is None:
        return text

    results = analyzer.analyze(text=text, entities=_PRESIDIO_ENTITIES, language="en")
    if not results:
        return text

    return anonymizer.anonymize(text=text, analyzer_results=results).text


# --- Public API ------------------------------------------------------------

def redact_pii(text: str) -> str:
    if not text:
        return text
    text = _regex_redact(text)
    text = _presidio_redact(text)
    return text


class PIIRedactionFilter(logging.Filter):
    """
    A `logging.Filter` that redacts PII from every log record's message
    before it's emitted, regardless of which module/logger produced it.
    Attach to the root logger (see `src/tgbot.py`) so it applies globally
    without needing to touch every individual `logging.info`/`.error` call
    site across the codebase.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:
            message = str(record.msg)
        record.msg = redact_pii(message)
        record.args = ()
        return True

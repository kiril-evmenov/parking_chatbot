import logging
import sys

import pytest

import src.guardrails as guardrails


def test_redact_pii_masks_email():
    text = "Contact user at jane.doe@example.com about the booking."
    result = guardrails.redact_pii(text)

    assert "jane.doe@example.com" not in result
    assert "[REDACTED_EMAIL]" in result


def test_redact_pii_masks_phone_number():
    text = "Please call 555-123-4567 to confirm."
    result = guardrails.redact_pii(text)

    assert "555-123-4567" not in result
    assert "[REDACTED_PHONE]" in result


def test_redact_pii_masks_plate_like_token():
    text = "Reservation for car AB1234C in Zone C."
    result = guardrails.redact_pii(text)

    assert "AB1234C" not in result
    assert "[REDACTED_PLATE]" in result


def test_redact_pii_empty_string_returns_empty():
    assert guardrails.redact_pii("") == ""
    assert guardrails.redact_pii(None) is None


def test_redact_pii_leaves_unrelated_text_untouched():
    text = "Database seeding complete!"
    assert guardrails.redact_pii(text) == text


def test_presidio_engines_load_successfully_when_installed():
    """presidio-analyzer/presidio-anonymizer are installed in this
    environment, so _get_presidio_engines should return working engines
    (not fall back to None)."""
    guardrails._get_presidio_engines.cache_clear()

    analyzer, anonymizer = guardrails._get_presidio_engines()

    assert analyzer is not None
    assert anonymizer is not None
    assert hasattr(analyzer, "analyze")


def test_presidio_engines_fall_back_gracefully_when_unavailable(monkeypatch):
    """If presidio-analyzer/presidio-anonymizer (or its spaCy model) can't be
    imported, `_get_presidio_engines` must return (None, None) instead of
    raising, and `redact_pii` must still work via the regex layer alone."""
    guardrails._get_presidio_engines.cache_clear()
    monkeypatch.setitem(sys.modules, "presidio_analyzer", None)

    try:
        analyzer, anonymizer = guardrails._get_presidio_engines()

        assert analyzer is None
        assert anonymizer is None

        text = "Email me at test@example.com"
        result = guardrails.redact_pii(text)
        assert "[REDACTED_EMAIL]" in result
    finally:
        guardrails._get_presidio_engines.cache_clear()


def test_pii_redaction_filter_redacts_message_and_clears_args():
    filt = guardrails.PIIRedactionFilter()
    record = logging.LogRecord(
        name="test",
        level=logging.ERROR,
        pathname=__file__,
        lineno=1,
        msg="Database Error for user %s: contact test@example.com",
        args=("Jane",),
        exc_info=None,
    )

    result = filt.filter(record)

    assert result is True
    assert "test@example.com" not in record.msg
    assert "[REDACTED_EMAIL]" in record.msg
    assert record.args == ()


def test_pii_redaction_filter_attached_to_logger_redacts_emitted_record(caplog):
    logger = logging.getLogger("test.guardrails.integration")
    logger.addFilter(guardrails.PIIRedactionFilter())

    with caplog.at_level(logging.ERROR, logger="test.guardrails.integration"):
        logger.error("Failed for %s", "jane.doe@example.com")

    assert len(caplog.records) == 1
    assert "jane.doe@example.com" not in caplog.records[0].getMessage()
    assert "[REDACTED_EMAIL]" in caplog.records[0].getMessage()

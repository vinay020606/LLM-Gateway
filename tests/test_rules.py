"""Tests for the routing rules engine and PII detection."""
import pytest
from app.rules.engine import detect_pii, evaluate, RuleDecision
from app.models import Message


def test_pii_email_detected():
    assert detect_pii("Contact me at john.doe@example.com") is True


def test_pii_phone_detected():
    assert detect_pii("Call me at 555-123-4567") is True


def test_pii_ssn_detected():
    assert detect_pii("My SSN is 123-45-6789") is True


def test_pii_clean_text():
    assert detect_pii("What is the best way to learn Python?") is False


def test_pii_in_messages_restricts_providers():
    messages = [Message(role="user", content="My email is test@example.com")]
    decision = evaluate(messages)
    assert decision.pii_detected is True
    assert len(decision.restricted_providers) > 0


def test_no_pii_no_restriction():
    messages = [Message(role="user", content="Explain binary search trees")]
    decision = evaluate(messages)
    assert decision.pii_detected is False


def test_latency_critical_flag():
    messages = [Message(role="user", content="Quick question")]
    decision = evaluate(messages, latency_critical=True)
    # Rules engine should handle latency_critical flag
    assert isinstance(decision, RuleDecision)

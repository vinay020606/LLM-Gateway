"""Tests for semantic message deduplication."""
import pytest
from app.optimizer.dedup import deduplicate
from app.models import Message


def test_no_dedup_short_conversation():
    messages = [
        Message(role="user", content="Hello"),
        Message(role="assistant", content="Hi there"),
    ]
    result, removed = deduplicate(messages)
    assert removed == 0
    assert len(result) == 2


def test_last_message_always_preserved():
    messages = [
        Message(role="user", content="Tell me about Python"),
        Message(role="assistant", content="Python is a programming language"),
        Message(role="user", content="Tell me about Python programming"),  # similar to first
    ]
    result, removed = deduplicate(messages, threshold=0.80)
    # Last user message must always be in result
    assert result[-1].content == "Tell me about Python programming"


def test_system_messages_preserved():
    messages = [
        Message(role="system", content="You are a helpful assistant."),
        Message(role="user", content="Hello"),
        Message(role="user", content="Hello again"),
    ]
    result, _ = deduplicate(messages)
    # System message must be preserved
    assert any(m.role == "system" for m in result)


def test_distinct_messages_not_deduped():
    messages = [
        Message(role="user", content="What is machine learning?"),
        Message(role="assistant", content="Machine learning is a subset of AI."),
        Message(role="user", content="How do I cook pasta?"),
        Message(role="assistant", content="Boil water, add pasta, cook 8-10 minutes."),
        Message(role="user", content="What is the capital of France?"),
    ]
    result, removed = deduplicate(messages)
    # Completely different topics — should not be deduped
    assert removed == 0

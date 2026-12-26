"""Tests for the 8-feature complexity classifier."""
import pytest
from app.classifier import classify
from app.models import ChatCompletionRequest, Message, RoutingTier


def _make_request(content: str, tools=None, turns: int = 1) -> ChatCompletionRequest:
    messages = [Message(role="user", content=content)]
    if turns > 1:
        for i in range(turns - 1):
            messages.insert(0, Message(role="assistant", content="Previous response."))
            messages.insert(0, Message(role="user", content="Earlier question."))
    return ChatCompletionRequest(model="auto", messages=messages, tools=tools)


def test_simple_query_routes_small():
    req = _make_request("What is 2 + 2?")
    result = classify(req)
    assert result.tier == RoutingTier.SMALL
    assert result.latency_ms < 50  # Must be fast


def test_code_query_boosts_score():
    req = _make_request("```python\ndef merge_sort(arr):\n    pass\n```\nFix this merge sort.")
    result = classify(req)
    assert result.feature_scores["code_presence"] == 80
    assert result.composite_score > 30


def test_long_conversation_escalates():
    req = _make_request("Simple question", turns=12)
    result = classify(req)
    assert result.feature_scores["conv_depth"] > 0


def test_reasoning_keywords_boost():
    req = _make_request("Analyze the trade-offs between microservices and monolithic architecture. Evaluate pros and cons.")
    result = classify(req)
    assert result.feature_scores["reasoning_keywords"] > 0


def test_tools_escalate_from_small():
    tools = [{"type": "function", "function": {"name": "search", "description": "Search"}}]
    req = _make_request("Search for something", tools=tools)
    result = classify(req)
    # With tools, should not stay SMALL
    assert result.tier in [RoutingTier.MEDIUM, RoutingTier.LARGE]


def test_large_prompt_scores_high():
    long_content = "word " * 2000  # ~2000 tokens approx
    req = _make_request(long_content)
    result = classify(req)
    assert result.feature_scores["token_count"] > 50


def test_composite_score_range():
    req = _make_request("Hello")
    result = classify(req)
    assert 0 <= result.composite_score <= 100


def test_vision_escalates_to_medium():
    messages = [Message(role="user", content=[
        {"type": "image_url", "image_url": {"url": "http://example.com/img.png"}},
        {"type": "text", "text": "What is in this image?"},
    ])]
    req = ChatCompletionRequest(model="auto", messages=messages)
    result = classify(req)
    assert result.tier in [RoutingTier.MEDIUM, RoutingTier.LARGE]

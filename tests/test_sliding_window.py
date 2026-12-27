"""
Unit tests for sliding window summarization.

Tests run without Redis or LiteLLM — all external calls are mocked.
"""
import pytest
import json
from unittest.mock import AsyncMock, patch, MagicMock
from app.models import Message
from app.optimizer import sliding_window


def make_messages(n: int, include_system: bool = False) -> list[Message]:
    msgs = []
    if include_system:
        msgs.append(Message(role="system", content="You are a helpful assistant."))
    for i in range(n):
        role = "user" if i % 2 == 0 else "assistant"
        msgs.append(Message(role=role, content=f"Turn {i + 1}: {'question' if role == 'user' else 'answer'} content here."))
    return msgs


@pytest.mark.asyncio
async def test_no_trigger_passthrough():
    """Fewer than trigger_turns → messages pass through unchanged."""
    msgs = make_messages(4)  # trigger is 8
    result, techniques = await sliding_window.apply(msgs, session_id="s1")
    assert result == msgs
    assert techniques == []


@pytest.mark.asyncio
async def test_no_session_id_naive_truncation():
    """No session_id → naive truncation keeping last N turns."""
    msgs = make_messages(12)
    result, techniques = await sliding_window.apply(msgs, session_id=None)
    assert "sliding_window_truncate" in techniques
    # Should keep only the last keep_turns non-system messages
    from app.config import get_settings
    keep = get_settings().sliding_window_keep_turns
    assert len([m for m in result if m.role != "system"]) == keep


@pytest.mark.asyncio
async def test_cache_miss_fires_background_task():
    """On Redis miss: return original messages, fire background task."""
    msgs = make_messages(10)

    with patch.object(sliding_window, "_load_state", new=AsyncMock(return_value=None)):
        with patch("asyncio.create_task") as mock_task:
            result, techniques = await sliding_window.apply(msgs, session_id="new_session")

    # Uncompressed passthrough
    assert result == msgs
    assert techniques == []
    # Background task was scheduled
    mock_task.assert_called_once()


@pytest.mark.asyncio
async def test_cache_hit_injects_summary():
    """On Redis hit: inject summary message + exact unsummarized turns."""
    msgs = make_messages(12)
    system_msgs = [m for m in msgs if m.role == "system"]
    non_system = [m for m in msgs if m.role != "system"]

    state = {
        "summary": "Earlier: user asked about X, assistant explained Y.",
        "summarized_through": 7,  # turns 0-7 summarized, turns 8-11 unsummarized
        "created_at": 1700000000,
    }

    with patch.object(sliding_window, "_load_state", new=AsyncMock(return_value=state)):
        result, techniques = await sliding_window.apply(msgs, session_id="existing_session")

    assert "sliding_window_cached" in techniques

    # First message should be the injected summary
    summary_msgs = [m for m in result if m.role == "system" and "SESSION CONTEXT" in m.content]
    assert len(summary_msgs) == 1
    assert "user asked about X" in summary_msgs[0].content

    # Should contain exactly the turns after summarized_through (turns 8-11 → 4 turns)
    non_sys_result = [m for m in result if "SESSION CONTEXT" not in (m.content or "")]
    assert len(non_sys_result) == 4


@pytest.mark.asyncio
async def test_no_turns_dropped_at_boundary():
    """
    Critical: turns between summarized_through and recent cutoff must NOT be dropped.
    Old bug: _split_conversation recalculated cutoff from total length,
    skipping turns that fell between the cached summary and the new cutoff.
    """
    # 15 turns. summarized_through=10. Turns 11-14 are unsummarized (4 turns).
    msgs = make_messages(15)
    non_system = [m for m in msgs if m.role != "system"]

    state = {
        "summary": "Summary of turns 0-10.",
        "summarized_through": 10,
        "created_at": 1700000000,
    }

    with patch.object(sliding_window, "_load_state", new=AsyncMock(return_value=state)):
        result, _ = await sliding_window.apply(msgs, session_id="boundary_session")

    # Turns 11, 12, 13, 14 must all appear in result (4 turns)
    non_sys_result = [m for m in result if "SESSION CONTEXT" not in (m.content or "")]
    assert len(non_sys_result) == 4

    # Verify they're the right turns (content matches)
    expected_contents = [non_system[i].content for i in range(11, 15)]
    actual_contents = [m.content for m in non_sys_result]
    assert actual_contents == expected_contents


@pytest.mark.asyncio
async def test_incremental_resummarize_fires_when_unsummarized_grows():
    """When unsummarized turns exceed re_trigger, incremental re-summarization fires."""
    # 20 turns. summarized_through=5 means 14 unsummarized turns → exceeds re_trigger=6
    msgs = make_messages(20)

    state = {
        "summary": "Old summary.",
        "summarized_through": 5,
        "created_at": 1700000000,
    }

    with patch.object(sliding_window, "_load_state", new=AsyncMock(return_value=state)):
        with patch("asyncio.create_task") as mock_task:
            result, techniques = await sliding_window.apply(msgs, session_id="growing_session")

    assert "sliding_window_cached" in techniques
    # Incremental re-summarization should be scheduled
    mock_task.assert_called_once()
    task_name = mock_task.call_args[1].get("name", "")
    assert "summary_incr" in task_name


@pytest.mark.asyncio
async def test_system_messages_preserved_in_output():
    """System messages from original request must appear in output alongside summary."""
    msgs = make_messages(10, include_system=True)

    state = {
        "summary": "Earlier conversation covered topic A.",
        "summarized_through": 5,
        "created_at": 1700000000,
    }

    with patch.object(sliding_window, "_load_state", new=AsyncMock(return_value=state)):
        result, techniques = await sliding_window.apply(msgs, session_id="sys_session")

    system_msgs = [m for m in result if m.role == "system"]
    # Original system message + injected summary message
    assert len(system_msgs) == 2
    original_sys = [m for m in system_msgs if "SESSION CONTEXT" not in m.content]
    assert len(original_sys) == 1
    assert original_sys[0].content == "You are a helpful assistant."


@pytest.mark.asyncio
async def test_initial_summarize_stores_correct_cutoff():
    """Background summarization stores summarized_through = cutoff - 1."""
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = "Summary text."

    non_system = make_messages(10)
    cutoff = 6  # keep last 4 turns → summarize first 6

    saved_state = {}

    async def fake_save(session_id, summary, summarized_through):
        saved_state["summary"] = summary
        saved_state["summarized_through"] = summarized_through

    mock_litellm = MagicMock()
    mock_litellm.acompletion = AsyncMock(return_value=mock_response)
    with patch.dict("sys.modules", {"litellm": mock_litellm}):
        with patch.object(sliding_window, "_save_state", new=fake_save):
            await sliding_window._summarize_initial("test_session", non_system, cutoff)

    assert saved_state["summarized_through"] == cutoff - 1  # 5
    assert saved_state["summary"] == "Summary text."


@pytest.mark.asyncio
async def test_incremental_summarize_advances_through():
    """Incremental summarization correctly advances summarized_through."""
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = "Updated merged summary."

    non_system = make_messages(20)
    old_through = 5
    new_cutoff = 16  # will summarize turns 6-15

    saved_state = {}

    async def fake_save(session_id, summary, summarized_through):
        saved_state["summary"] = summary
        saved_state["summarized_through"] = summarized_through

    mock_litellm = MagicMock()
    mock_litellm.acompletion = AsyncMock(return_value=mock_response)
    with patch.dict("sys.modules", {"litellm": mock_litellm}):
        with patch.object(sliding_window, "_save_state", new=fake_save):
            await sliding_window._summarize_incremental(
                "test_session", "Old summary.", old_through, non_system, new_cutoff
            )

    assert saved_state["summarized_through"] == new_cutoff - 1  # 15
    assert saved_state["summary"] == "Updated merged summary."


@pytest.mark.asyncio
async def test_fallback_on_litellm_failure():
    """If LiteLLM fails, entity-list fallback is stored instead of crashing."""
    non_system = make_messages(10)

    saved_state = {}

    async def fake_save(session_id, summary, summarized_through):
        saved_state["summary"] = summary
        saved_state["summarized_through"] = summarized_through

    mock_litellm = MagicMock()
    mock_litellm.acompletion = AsyncMock(side_effect=Exception("API down"))
    with patch.dict("sys.modules", {"litellm": mock_litellm}):
        with patch.object(sliding_window, "_save_state", new=fake_save):
            await sliding_window._summarize_initial("fail_session", non_system, 6)

    assert "summarized_through" in saved_state
    # Fallback summary stored — doesn't crash
    assert saved_state["summary"] is not None

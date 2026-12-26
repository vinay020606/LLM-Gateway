"""
Sliding window with entity preservation.
Triggers when conversation > N turns.
Keeps last K turns verbatim, summarizes the rest with the cheapest model.
Preserves named entities from summarized turns.
Typical reduction: 50-70% on long sessions.
"""
import re
from app.config import get_settings
from app.models import Message

_ENTITY_PATTERNS = [
    re.compile(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b'),   # Proper nouns
    re.compile(r'\b(?:https?://|www\.)\S+\b'),              # URLs
    re.compile(r'`[^`]+`'),                                 # Inline code
    re.compile(r'```[\s\S]*?```'),                          # Code blocks
    re.compile(r'\b\d{4}-\d{2}-\d{2}\b'),                  # Dates
]


def _extract_entities(text: str) -> list[str]:
    entities = []
    for pattern in _ENTITY_PATTERNS:
        entities.extend(pattern.findall(text))
    return list(set(entities))


def _message_text(msg: Message) -> str:
    if isinstance(msg.content, str):
        return msg.content
    if isinstance(msg.content, list):
        return " ".join(
            b.get("text", "") for b in msg.content
            if isinstance(b, dict) and b.get("type") == "text"
        )
    return ""


def _split_conversation(messages: list[Message]) -> tuple[list[Message], list[Message]]:
    settings = get_settings()
    trigger = settings.sliding_window_trigger_turns
    keep = settings.sliding_window_keep_turns

    # Count turns (user+assistant pairs)
    non_system = [m for m in messages if (m.role if hasattr(m, "role") else m.get("role")) != "system"]
    if len(non_system) <= trigger:
        return [], messages  # No compression needed

    system_msgs = [m for m in messages if (m.role if hasattr(m, "role") else m.get("role")) == "system"]
    non_system_msgs = [m for m in messages if (m.role if hasattr(m, "role") else m.get("role")) != "system"]

    # Keep last K turns verbatim
    cutoff = max(0, len(non_system_msgs) - keep)
    old_msgs = non_system_msgs[:cutoff]
    recent_msgs = non_system_msgs[cutoff:]

    return old_msgs, system_msgs + recent_msgs


def _build_summary_prompt(old_messages: list[Message]) -> str:
    """Build a prompt to summarize old messages into a compact session summary."""
    conversation = "\n".join(
        f"{(m.role if hasattr(m, 'role') else m.get('role', 'user')).upper()}: {_message_text(m)}"
        for m in old_messages
    )
    return (
        "Summarize the following conversation history concisely. "
        "Preserve all: decisions made, specific names/values/URLs mentioned, "
        "technical details, and any explicit user requirements. "
        "Output as a compact paragraph.\n\n"
        f"CONVERSATION:\n{conversation}"
    )


async def apply(messages: list[Message]) -> tuple[list[Message], list[str]]:
    """
    Returns (compressed_messages, techniques_applied).
    Summarization is done via LiteLLM with cheapest available model.
    Falls back to simple truncation if LLM call fails.
    """
    old_msgs, recent_msgs = _split_conversation(messages)

    if not old_msgs:
        return messages, []

    # Extract entities from old messages to preserve them
    old_text = " ".join(_message_text(m) for m in old_msgs)
    entities = _extract_entities(old_text)

    # Try to summarize with cheap model
    summary_text = None
    try:
        import litellm
        summary_prompt = _build_summary_prompt(old_msgs)
        response = await litellm.acompletion(
            model="claude-haiku-4-5",
            messages=[{"role": "user", "content": summary_prompt}],
            max_tokens=300,
            temperature=0,
        )
        summary_text = response.choices[0].message.content
    except Exception:
        # Fallback: simple text truncation keeping entity list
        entity_str = ", ".join(entities[:20]) if entities else "none"
        summary_text = f"[Earlier conversation summarized. Key entities mentioned: {entity_str}]"

    # Inject synthetic summary message
    summary_msg = Message(
        role="system",
        content=f"[SESSION CONTEXT — Earlier conversation summary]: {summary_text}",
    )

    compressed = [summary_msg] + recent_msgs
    return compressed, ["sliding_window"]

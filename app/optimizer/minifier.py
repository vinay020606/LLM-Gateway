"""
Prompt minifier — reduces token count on verbose user messages.

Decision pipeline (< 1ms for passes 1-2):

  < 50 tokens              → skip (overhead not worth it)
  content_ratio < 0.40     → regex filler strip (free, always runs first)
  > 150 tokens + tier MEDIUM/LARGE + content_ratio < 0.42
                           → Haiku rewrite (200-400ms, only when economics justify)
  content_ratio >= 0.60    → skip (already dense, don't touch)

content_ratio = non-stopword tokens / total tokens
  < 0.40 → 60%+ filler words  → rewrite candidate
  > 0.60 → technical/dense    → leave alone

Economics: Haiku rewrite only profitable when routing to MEDIUM ($3/M) or LARGE ($15/M).
On SMALL tier ($0.80/M), rewrite cost exceeds savings at typical prompt sizes.
"""
import re
import asyncio
import litellm
import structlog
from app.models import Message, RoutingTier

logger = structlog.get_logger()

# Common English stop words (subset focused on conversational filler)
_STOPS = {
    "i", "me", "my", "we", "our", "you", "your", "he", "she", "it", "they",
    "is", "am", "are", "was", "were", "be", "been", "being", "have", "has",
    "had", "do", "does", "did", "will", "would", "could", "should", "may",
    "might", "must", "shall", "can", "a", "an", "the", "and", "but", "or",
    "so", "if", "as", "at", "by", "for", "in", "of", "on", "to", "up",
    "with", "that", "this", "these", "those", "just", "very", "really",
    "quite", "maybe", "perhaps", "please", "thanks", "thank", "hey", "hi",
    "hello", "okay", "ok", "yes", "no", "not", "also", "well", "actually",
}

# Filler phrases to strip via regex (safe — always semantically empty)
_FILLER_PATTERNS = [
    r"^hey[,\s]+",
    r"^hi[,\s]+",
    r"^hello[,\s]+",
    r"\bso\s+i\s+was\s+(just\s+)?wondering\b",
    r"\bi\s+was\s+wondering\s+if\s+(you\s+could\s+)?(maybe\s+)?",
    r"\bcould\s+you\s+maybe\b",
    r"\bi\s+would\s+really\s+appreciate\s+it\s+if\b",
    r"\bplease\s+help\s+me\s+understand\b",
    r"\bi\s+(just\s+)?want(ed)?\s+to\s+(ask|know|understand)\b",
    r"\bi\s+hope\s+this\s+makes\s+sense\b",
    r"\bas\s+i\s+mentioned\s+(earlier|before|previously)\b",
    r"\bjust\s+to\s+(clarify|confirm|check)\b",
    r"\bif\s+(that\s+makes?\s+sense|you\s+know\s+what\s+i\s+mean)\b",
    r",?\s*(thanks|thank\s+you|please\s+and\s+thank\s+you)[!.]?\s*$",
]

_REWRITE_SYSTEM = (
    "Rewrite the user message to be concise and direct. "
    "Keep ALL technical specifics, constraints, and requirements. "
    "Remove filler phrases, social padding, and redundant words. "
    "Return ONLY the rewritten message — no explanation, no prefix."
)


def _content_ratio(text: str) -> float:
    words = re.findall(r"\b\w+\b", text.lower())
    if not words:
        return 1.0
    content = [w for w in words if w not in _STOPS]
    return len(content) / len(words)


def _token_estimate(text: str) -> int:
    return max(1, len(text) // 4)


def _strip_filler(text: str) -> str:
    for pattern in _FILLER_PATTERNS:
        text = re.sub(pattern, " ", text, flags=re.IGNORECASE)
    return re.sub(r"\s{2,}", " ", text).strip()


async def minify(messages: list[Message], tier: RoutingTier) -> tuple[list[Message], bool]:
    """
    Minify the last user message if it meets the trigger criteria.
    Returns (updated_messages, was_minified).
    """
    # Find last user message index
    last_user_idx = None
    for i in range(len(messages) - 1, -1, -1):
        role = messages[i].role if hasattr(messages[i], "role") else messages[i].get("role")
        if role == "user":
            last_user_idx = i
            break

    if last_user_idx is None:
        return messages, False

    msg = messages[last_user_idx]
    content = msg.content if hasattr(msg, "content") else msg.get("content", "")

    if not isinstance(content, str):
        return messages, False

    tokens = _token_estimate(content)
    ratio = _content_ratio(content)

    # Skip short or already-dense prompts
    if tokens < 50 or ratio >= 0.60:
        return messages, False

    # Pass 1: regex filler strip (always free)
    stripped = _strip_filler(content)
    stripped_tokens = _token_estimate(stripped)
    improved = stripped_tokens < tokens * 0.85  # only keep if ≥15% reduction

    # Pass 2: Haiku rewrite — only for large verbose prompts on expensive tiers
    if (tokens > 150
            and tier in (RoutingTier.MEDIUM, RoutingTier.LARGE)
            and ratio < 0.42):
        try:
            result = await litellm.acompletion(
                model="anthropic/claude-haiku-4-5",
                messages=[
                    {"role": "system", "content": _REWRITE_SYSTEM},
                    {"role": "user", "content": content},
                ],
                max_tokens=min(tokens, 500),
                temperature=0,
            )
            rewritten = result.choices[0].message.content.strip()
            if rewritten and _token_estimate(rewritten) < tokens * 0.75:
                stripped = rewritten
                improved = True
        except Exception as e:
            logger.warning("minifier_rewrite_failed", error=str(e))
            # Fall through — use regex-stripped version if available

    if not improved:
        return messages, False

    updated = list(messages)
    updated[last_user_idx] = Message(role="user", content=stripped)
    return updated, True

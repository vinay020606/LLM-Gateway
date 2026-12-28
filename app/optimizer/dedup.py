"""
Semantic message deduplication.
Embeds each message, removes pairs with cosine similarity > threshold.
Keeps the most recent of duplicate pairs.
Typical reduction: 15-25%.
"""
from typing import Optional, TYPE_CHECKING
from app.config import get_settings

if TYPE_CHECKING:
    import numpy as np
    from fastembed import TextEmbedding

_embedder = None


def _get_embedder():
    global _embedder
    if _embedder is None:
        from fastembed import TextEmbedding  # lazy import — not needed at module load time
        _embedder = TextEmbedding("BAAI/bge-small-en-v1.5")
    return _embedder


def _message_text(msg) -> str:
    content = msg.content if hasattr(msg, "content") else msg.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"
        )
    return ""


def deduplicate(messages: list, threshold: float | None = None) -> tuple[list, int]:
    """
    Returns (deduplicated_messages, removed_count).
    Never removes system prompt or the last user message.
    """
    settings = get_settings()
    threshold = threshold or settings.dedup_similarity_threshold

    # system + user + 1 assistant = 3 messages — nothing can be a duplicate
    if len(messages) <= 3:
        return messages, 0

    import numpy as np  # lazy import
    embedder = _get_embedder()
    texts = [_message_text(m) for m in messages]

    # Embed all messages at once (batch is faster)
    embeddings = list(embedder.embed(texts))
    embeddings = [np.array(e) for e in embeddings]

    keep = [True] * len(messages)

    # Never remove: system messages (index 0 if present) or last message
    protected = set()
    for i, msg in enumerate(messages):
        role = msg.role if hasattr(msg, "role") else msg.get("role", "")
        if role == "system":
            protected.add(i)
    protected.add(len(messages) - 1)

    for i in range(len(messages)):
        if not keep[i] or i in protected:
            continue
        for j in range(i + 1, len(messages)):
            if not keep[j] or j in protected:
                continue
            # Cosine similarity
            a, b = embeddings[i], embeddings[j]
            norm_a, norm_b = np.linalg.norm(a), np.linalg.norm(b)
            if norm_a == 0 or norm_b == 0:
                continue
            sim = float(np.dot(a, b) / (norm_a * norm_b))
            if sim >= threshold:
                # Remove the older message (keep the newer one at index j)
                keep[i] = False
                break

    result = [msg for i, msg in enumerate(messages) if keep[i]]
    removed = len(messages) - len(result)
    return result, removed

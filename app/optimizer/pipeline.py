"""
Token optimization pipeline.
Order: dedup → sliding window.
IMPORTANT: classification must happen on ORIGINAL messages before this runs.
"""
from app.models import ChatCompletionRequest, OptimizationResult, Message
from app.optimizer import dedup, sliding_window
from app.optimizer.minifier import minify
from app.config import get_settings


def _count_tokens(messages: list[Message]) -> int:
    total = 0
    for msg in messages:
        content = msg.content if hasattr(msg, "content") else msg.get("content", "")
        if isinstance(content, str):
            total += len(content) // 4
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    total += len(block.get("text", "")) // 4
    return max(1, total)


async def run(request: ChatCompletionRequest, original_tokens: int, tier=None) -> OptimizationResult:
    from app.models import RoutingTier
    messages = list(request.messages)
    techniques: list[str] = []

    # Step 1: semantic deduplication
    messages, removed = dedup.deduplicate(messages)
    if removed > 0:
        techniques.append("semantic_dedup")

    # Step 2: sliding window + background summarization (zero latency on cache miss)
    messages, sw_techniques = await sliding_window.apply(messages, session_id=request.session_id)
    techniques.extend(sw_techniques)

    # Step 3: prompt minification (filler strip + optional Haiku rewrite)
    effective_tier = tier or RoutingTier.SMALL
    messages, was_minified = await minify(messages, effective_tier)
    if was_minified:
        techniques.append("prompt_minify")

    compressed_tokens = _count_tokens(messages)
    ratio = 1.0 - (compressed_tokens / original_tokens) if original_tokens > 0 else 0.0

    return OptimizationResult(
        compressed_messages=messages,
        original_tokens=original_tokens,
        compressed_tokens=compressed_tokens,
        compression_ratio=round(ratio, 4),
        techniques_applied=techniques,
    )

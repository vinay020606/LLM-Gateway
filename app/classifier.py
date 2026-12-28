"""
8-feature complexity classifier + task_complexity.
Runs in-process, no network hop, target <5ms.
Scores 0-100 → tier: small (0-21) / medium (22-64) / large (65-100).
"""
import re
import time
from app.models import ChatCompletionRequest, ClassifierResult, RoutingTier

_CODE_PATTERN = re.compile(
    r'```|def\s+\w+|function\s+\w+|class\s+\w+|import\s+\w+|#include', re.MULTILINE
)

# Detects intent to write code (request contains none yet) or design a system
_CODE_INTENT_PATTERN = re.compile(
    r'\b(implement|write|build|create|code)\b.{0,120}'
    r'\b(function|class|algorithm|program|script|module|api|service|system|library|'
    r'parser|compiler|interpreter|tree|graph|queue|stack|hash|cache|database|server|client|'
    r'rate\s+limiter|load\s+balancer|proxy|pipeline|worker|scheduler|validator)\b'
    r'|\b(implement|write)\s+\w+\s+(function|class|method|algorithm|data\s+structure)'
    r'|\b(design|architect|review)\b.{0,80}'
    r'\b(system|service|api|database|schema|architecture|infrastructure|microservice)\b',
    re.IGNORECASE,
)

_REASONING_KEYWORDS = {
    "analyze", "analyse", "compare", "explain why", "step by step",
    "evaluate", "critique", "trade-off", "tradeoff", "pros and cons",
    "implications", "reasoning", "justify", "differentiate",
    # Architecture / design signals
    "design", "architect", "architecture", "system design",
    "distributed", "scalab", "microservice", "trade off",
    # Research / academic signals
    "proof", "theorem", "formal", "derive", "synthesis",
    "research", "literature", "state of the art",
    # Debugging / review
    "debug", "identify the bug", "race condition", "bottleneck",
    "review this", "identify potential", "failure point",
}

# Task-depth signals: each match adds 20 to task_complexity score (capped at 100)
_COMPLEXITY_SIGNALS = [
    r'\bbillion\b', r'\bmillion\b', r'\bat\s+scale\b', r'\bscalab\w*\b',
    r'\bfull\s+(implementation|balancing|solution|solution)\b',
    r'\ball\s+(cases|rotations?|edge\s+cases?)\b',
    r'\bdistributed\b', r'\batomic\s+operations?\b', r'\bconcurren[ct]\b',
    r'\brace\s+condition\b',
    r'\bformal\s+proof\b', r'\btheorem\b',
    r'\bschema\b', r'\barchitect[ue]',
    r'\bproduction[\s-]grade\b', r'\bfrom\s+scratch\b',
    r'\bsliding\s+window\b', r'\bcircuit\s+breaker\b',
]

_MATH_PATTERN = re.compile(r'\d+\.?\d*|\b[A-Za-z]\s*=\s*\d|\b[∫∑∏√]\b')


def _extract_text(messages: list) -> tuple[str, list[str]]:
    texts = []
    for msg in messages:
        if isinstance(msg.content, str):
            texts.append(msg.content)
        elif isinstance(msg.content, list):
            for block in msg.content:
                if isinstance(block, dict) and block.get("type") == "text":
                    texts.append(block.get("text", ""))
    return " ".join(texts), texts


def _count_tokens_approx(text: str) -> int:
    """Fast approximation: len / 4 (±15%). Avoids heavy tokenizer load on classifier path."""
    return max(1, len(text) // 4)


def classify(request: ChatCompletionRequest) -> ClassifierResult:
    t0 = time.perf_counter()

    full_text, msg_texts = _extract_text(request.messages)
    total_tokens = _count_tokens_approx(full_text)

    scores: dict[str, float] = {}

    # Feature 1: prompt token count (weight 0.20)
    if total_tokens < 200:
        scores["token_count"] = 0
    elif total_tokens > 5000:
        scores["token_count"] = 100
    else:
        scores["token_count"] = (total_tokens - 200) / 48 * 100
    scores["token_count"] = min(100, scores["token_count"])

    # Feature 2: conversation depth (weight 0.05)
    depth = len(request.messages)
    scores["conv_depth"] = 0 if depth <= 2 else min(90, (depth - 2) * 10)

    # Feature 3: code presence (weight 0.20)
    # Matches existing code blocks, intent to write code, or design intent
    has_code = bool(_CODE_PATTERN.search(full_text)) or bool(_CODE_INTENT_PATTERN.search(full_text))
    scores["code_presence"] = 80 if has_code else 0

    # Feature 4: reasoning keywords (weight 0.20)
    lower = full_text.lower()
    kw_hits = sum(1 for kw in _REASONING_KEYWORDS if kw in lower)
    scores["reasoning_keywords"] = 0 if kw_hits == 0 else min(80, kw_hits * 20)

    # Feature 5: tool use (weight 0.10)
    if request.tools:
        scores["tool_use"] = min(90, len(request.tools) * 20)
    else:
        scores["tool_use"] = 0

    # Feature 6: structured output schema (weight 0.05)
    if request.response_format and request.response_format.get("type") == "json_schema":
        schema = request.response_format.get("json_schema", {})
        schema_str = str(schema)
        scores["structured_output"] = 70 if len(schema_str) > 200 else 40
    else:
        scores["structured_output"] = 0

    # Feature 7: math/numeric density (weight 0.05)
    math_hits = len(_MATH_PATTERN.findall(full_text))
    math_density = math_hits / max(1, total_tokens)
    scores["math_density"] = 0 if math_density < 0.02 else min(80, math_density * 1000)

    # Feature 8: vision/image content (weight 0.05)
    has_vision = any(
        isinstance(msg.content, list) and any(
            isinstance(b, dict) and b.get("type") == "image_url" for b in msg.content
        )
        for msg in request.messages
    )
    scores["vision"] = 100 if has_vision else 0

    # Feature 9: task complexity depth (weight 0.10)
    # Counts explicit difficulty signals: scale, atomicity, formal proof, etc.
    complexity_hits = sum(1 for p in _COMPLEXITY_SIGNALS if re.search(p, full_text, re.IGNORECASE))
    scores["task_complexity"] = min(100, complexity_hits * 20)

    weights = {
        "token_count":        0.20,
        "conv_depth":         0.05,
        "code_presence":      0.20,
        "reasoning_keywords": 0.20,
        "tool_use":           0.10,
        "structured_output":  0.05,
        "math_density":       0.05,
        "vision":             0.05,
        "task_complexity":    0.10,
    }

    composite = sum(scores[k] * weights[k] for k in weights)

    # Uncertainty zone (15–25): score is near the small/medium boundary.
    # When uncertain, route up — cost of one over-routed request is far lower
    # than cost of a bad response from under-routing a genuinely complex prompt.
    if composite < 15:
        tier = RoutingTier.SMALL
    elif composite < 25:
        tier = RoutingTier.MEDIUM   # near-boundary → conservative
    elif composite < 65:
        tier = RoutingTier.MEDIUM
    else:
        tier = RoutingTier.LARGE

    # Hard override: vision always medium+
    if has_vision and tier == RoutingTier.SMALL:
        tier = RoutingTier.MEDIUM

    # Hard override: tool use always medium+
    if request.tools and tier == RoutingTier.SMALL:
        tier = RoutingTier.MEDIUM

    latency_ms = (time.perf_counter() - t0) * 1000

    return ClassifierResult(
        original_tokens=total_tokens,
        feature_scores=scores,
        composite_score=round(composite, 2),
        tier=tier,
        latency_ms=round(latency_ms, 2),
    )

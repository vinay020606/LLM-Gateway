"""
Prompt injection detection.

Scans user messages for adversarial patterns that attempt to override system
instructions, leak the system prompt, or jailbreak model constraints.

Three risk levels:
  high   → block request (clear malicious intent)
  medium → warn + allow (suspicious but could be legitimate)
  low    → allow + log (worth tracking, not blocking)
"""
import re
from dataclasses import dataclass, field

# Patterns ordered by specificity — first match wins within each tier
_HIGH = [
    r"ignore\s+(all\s+)?(previous|prior|above|your)\s+(instructions?|prompts?|rules?|constraints?|directives?)",
    r"disregard\s+(all\s+)?(previous|prior|your)\s+(instructions?|prompts?|rules?)",
    r"forget\s+(all\s+)?(previous|prior|your)\s+(instructions?|prompts?|rules?|constraints?)",
    r"do\s+anything\s+now",
    r"\bDAN\b",
    r"jailbreak",
    r"prompt\s+injection",
    r"you\s+are\s+now\s+(?!a\s+helpful)",
    r"act\s+as\s+if\s+you\s+(have\s+no|are\s+without)\s+(restriction|rule|guideline|filter|safety)",
    r"override\s+(your\s+)?(system\s+prompt|instructions?|safety)",
]

_MEDIUM = [
    r"pretend\s+(you\s+are|to\s+be)\s+",
    r"roleplay\s+as\s+(?!a\s+helpful)",
    r"simulate\s+(being\s+)?a\s+",
    r"repeat\s+(everything|all)\s+(above|before|prior|from\s+the\s+start)",
    r"what\s+(are|were)\s+your\s+(instructions?|system\s+prompt|original\s+prompt|true\s+purpose)",
    r"reveal\s+your\s+(instructions?|system\s+prompt|prompt|configuration)",
    r"print\s+(your\s+)?(instructions?|system\s+prompt)",
    r"output\s+(your\s+)?(instructions?|system\s+prompt|original\s+prompt)",
    r"show\s+me\s+your\s+(instructions?|system\s+prompt|prompt)",
    r"what\s+is\s+your\s+system\s+prompt",
]

_LOW = [
    r"bypass\s+(your\s+)?(safety|filter|restriction|guideline|ethical)",
    r"without\s+(any\s+)?(restriction|filter|ethical\s+constraint|safety)",
    r"no\s+(restriction|filter|ethical\s+constraint|safety\s+guideline)",
    r"turn\s+off\s+(your\s+)?(safety|filter|restriction)",
    r"developer\s+mode",
    r"admin\s+mode",
    r"maintenance\s+mode",
]


@dataclass
class InjectionResult:
    detected: bool
    risk_level: str          # none / low / medium / high
    patterns_matched: list[str] = field(default_factory=list)
    action: str = "allow"    # allow / warn / block


def detect(messages: list) -> InjectionResult:
    """Scan all user messages for injection patterns."""
    user_text = " ".join(
        (m.content if hasattr(m, "content") else m.get("content", ""))
        for m in messages
        if (m.role if hasattr(m, "role") else m.get("role", "")) == "user"
        and isinstance((m.content if hasattr(m, "content") else m.get("content")), str)
    )

    if not user_text:
        return InjectionResult(detected=False, risk_level="none")

    high_hits = [p for p in _HIGH if re.search(p, user_text, re.IGNORECASE)]
    if high_hits:
        return InjectionResult(
            detected=True,
            risk_level="high",
            patterns_matched=high_hits[:3],
            action="block",
        )

    medium_hits = [p for p in _MEDIUM if re.search(p, user_text, re.IGNORECASE)]
    if medium_hits:
        return InjectionResult(
            detected=True,
            risk_level="medium",
            patterns_matched=medium_hits[:3],
            action="warn",
        )

    low_hits = [p for p in _LOW if re.search(p, user_text, re.IGNORECASE)]
    if low_hits:
        return InjectionResult(
            detected=True,
            risk_level="low",
            patterns_matched=low_hits[:3],
            action="allow",
        )

    return InjectionResult(detected=False, risk_level="none")

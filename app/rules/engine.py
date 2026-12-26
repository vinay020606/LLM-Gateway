"""
Rules engine — loaded from DB at startup, hot-reloadable via /admin/rules/reload.
Evaluated in priority order. First matching rule wins per rule type.
"""
import asyncio
import re
from dataclasses import dataclass, field
from typing import Any, Optional
from sqlalchemy import text
from app.db import get_engine
from app.models import RoutingTier

_PII_PATTERNS = [
    re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'),  # Email
    re.compile(r'\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b'),                      # Phone US
    re.compile(r'\b\d{3}-\d{2}-\d{4}\b'),                                   # SSN
    re.compile(r'\bcard\s*(?:number|num|#)?\s*:?\s*\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b', re.I),  # Credit card
    re.compile(r'\bpassword\s*[:=]\s*\S+', re.I),                           # Password
]


@dataclass
class Rule:
    name: str
    priority: int
    condition: dict
    action: dict
    enabled: bool = True


_rules: list[Rule] = []
_lock = asyncio.Lock()


async def load_rules() -> None:
    global _rules
    try:
        engine = await get_engine()
        async with engine.connect() as conn:
            result = await conn.execute(
                text("SELECT name, priority, condition, action, enabled FROM routing_rules ORDER BY priority")
            )
            rows = result.fetchall()
        async with _lock:
            _rules = [Rule(r[0], r[1], r[2], r[3], r[4]) for r in rows]
    except Exception:
        # Keep existing rules if DB is unreachable
        pass


def detect_pii(text: str) -> bool:
    return any(p.search(text) for p in _PII_PATTERNS)


def _extract_text_from_messages(messages: list) -> str:
    parts = []
    for msg in messages:
        content = msg.content if hasattr(msg, "content") else msg.get("content", "")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for b in content:
                if isinstance(b, dict) and b.get("type") == "text":
                    parts.append(b.get("text", ""))
    return " ".join(parts)


@dataclass
class RuleDecision:
    restricted_providers: list[str] = field(default_factory=list)
    max_tier: Optional[RoutingTier] = None
    strategy: Optional[str] = None
    rules_applied: list[str] = field(default_factory=list)
    pii_detected: bool = False


def evaluate(
    messages: list,
    daily_spend_usd: float = 0.0,
    has_tools: bool = False,
    latency_critical: bool = False,
) -> RuleDecision:
    decision = RuleDecision()

    # PII detection always runs regardless of rules
    full_text = _extract_text_from_messages(messages)
    decision.pii_detected = detect_pii(full_text)

    if decision.pii_detected:
        decision.restricted_providers = ["bedrock", "local"]
        decision.rules_applied.append("pii-auto-restrict")

    for rule in _rules:
        if not rule.enabled:
            continue
        cond = rule.condition
        matched = False

        if "pii_detected" in cond and cond["pii_detected"] == decision.pii_detected:
            matched = True
        elif "daily_spend_gt_usd" in cond and daily_spend_usd > cond["daily_spend_gt_usd"]:
            matched = True
        elif "header_x_latency_critical" in cond and cond["header_x_latency_critical"] == latency_critical:
            matched = True

        if matched:
            action = rule.action
            if "restrict_providers" in action:
                decision.restricted_providers = action["restrict_providers"]
            if "max_tier" in action:
                tier_map = {"small": RoutingTier.SMALL, "medium": RoutingTier.MEDIUM, "large": RoutingTier.LARGE}
                decision.max_tier = tier_map.get(action["max_tier"])
            if "strategy" in action:
                decision.strategy = action["strategy"]
            decision.rules_applied.append(rule.name)

    return decision

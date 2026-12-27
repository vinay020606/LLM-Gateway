"""
Cost dashboard — queries the traces table for spend breakdowns.

Endpoints exposed via main.py:
  GET /admin/spend?period=24h&by=user
  GET /admin/spend?period=24h&by=model
  GET /admin/spend?period=24h&by=provider
  GET /admin/spend?period=7d&by=tag
"""
from app.db import get_engine
from sqlalchemy import text
from datetime import datetime, timedelta, timezone


_PERIOD_MAP = {
    "1h":  "1 hour",
    "24h": "24 hours",
    "7d":  "7 days",
    "30d": "30 days",
}

_GROUP_COLS = {
    "user":     "user_id",
    "model":    "model",
    "provider": "provider",
    "tag":      "tag",
    "tier":     "tier",
}


async def get_spend(period: str = "24h", by: str = "user") -> dict:
    interval = _PERIOD_MAP.get(period, "24 hours")
    group_col = _GROUP_COLS.get(by, "user_id")

    engine = get_engine()
    async with engine.connect() as conn:
        rows = await conn.execute(text(f"""
            SELECT
                {group_col}                          AS group_key,
                COUNT(*)                             AS requests,
                SUM(actual_usd)                      AS total_cost_usd,
                SUM(saved_usd)                       AS total_saved_usd,
                SUM(prompt_tokens + completion_tokens) AS total_tokens,
                AVG(total_latency_ms)                AS avg_latency_ms,
                SUM(CASE WHEN cache_hit THEN 1 ELSE 0 END)::float / COUNT(*) AS cache_hit_rate
            FROM traces
            WHERE created_at >= NOW() - INTERVAL '{interval}'
              AND actual_usd IS NOT NULL
            GROUP BY {group_col}
            ORDER BY total_cost_usd DESC NULLS LAST
            LIMIT 50
        """))

        summary = await conn.execute(text(f"""
            SELECT
                COUNT(*)            AS total_requests,
                SUM(actual_usd)     AS total_cost_usd,
                SUM(saved_usd)      AS total_saved_usd,
                SUM(CASE WHEN cache_hit THEN 1 ELSE 0 END)::float / NULLIF(COUNT(*), 0) AS cache_hit_rate,
                AVG(total_latency_ms) AS avg_latency_ms
            FROM traces
            WHERE created_at >= NOW() - INTERVAL '{interval}'
        """))

        summary_row = summary.fetchone()
        breakdown = [
            {
                "group": row.group_key or "unknown",
                "requests": row.requests,
                "cost_usd": round(float(row.total_cost_usd or 0), 6),
                "saved_usd": round(float(row.total_saved_usd or 0), 6),
                "total_tokens": int(row.total_tokens or 0),
                "avg_latency_ms": round(float(row.avg_latency_ms or 0), 1),
                "cache_hit_rate": round(float(row.cache_hit_rate or 0), 3),
            }
            for row in rows.fetchall()
        ]

    return {
        "period": period,
        "group_by": by,
        "summary": {
            "total_requests": int(summary_row.total_requests or 0),
            "total_cost_usd": round(float(summary_row.total_cost_usd or 0), 6),
            "total_saved_usd": round(float(summary_row.total_saved_usd or 0), 6),
            "cache_hit_rate": round(float(summary_row.cache_hit_rate or 0), 3),
            "avg_latency_ms": round(float(summary_row.avg_latency_ms or 0), 1),
        },
        "breakdown": breakdown,
    }

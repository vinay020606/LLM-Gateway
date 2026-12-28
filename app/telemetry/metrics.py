"""
Prometheus metrics — aligns with OpenTelemetry GenAI semantic conventions.
Exposed at GET /metrics.
"""
from prometheus_client import Counter, Histogram, Gauge, CollectorRegistry

REGISTRY = CollectorRegistry()

requests_total = Counter(
    "llmgw_requests_total",
    "Total requests processed",
    ["method", "tier", "provider", "model", "cache_hit"],
    registry=REGISTRY,
)

cost_actual = Counter(
    "llmgw_cost_usd_total",
    "Actual LLM API cost in USD",
    ["provider", "model", "tag"],
    registry=REGISTRY,
)

cost_saved = Counter(
    "llmgw_cost_saved_usd_total",
    "Cost saved vs routing everything to Opus",
    ["provider", "model"],
    registry=REGISTRY,
)

latency_seconds = Histogram(
    "llmgw_request_latency_seconds",
    "End-to-end request latency",
    ["method", "provider", "model"],
    buckets=[0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0],
    registry=REGISTRY,
)

ttft_seconds = Histogram(
    "llmgw_ttft_seconds",
    "Time to first token",
    ["provider", "model"],
    buckets=[0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0],
    registry=REGISTRY,
)

tokens_input = Counter(
    "llmgw_tokens_input_total",
    "Input tokens consumed",
    ["provider", "model"],
    registry=REGISTRY,
)

tokens_output = Counter(
    "llmgw_tokens_output_total",
    "Output tokens generated",
    ["provider", "model"],
    registry=REGISTRY,
)

compression_ratio = Histogram(
    "llmgw_compression_ratio",
    "Token compression ratio (1 = no compression)",
    ["tier"],
    buckets=[0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 1.0],
    registry=REGISTRY,
)

cache_hits_total = Counter(
    "llmgw_cache_hits_total",
    "Cache hits by cache level",
    ["level"],  # exact | semantic
    registry=REGISTRY,
)

errors_total = Counter(
    "llmgw_errors_total",
    "Errors by provider",
    ["provider", "error_type"],
    registry=REGISTRY,
)

classifier_latency_ms = Histogram(
    "llmgw_classifier_latency_ms",
    "Classifier latency in milliseconds",
    buckets=[1, 2, 3, 5, 10, 20],
    registry=REGISTRY,
)

injection_detections_total = Counter(
    "llmgw_injection_detections_total",
    "Prompt injection detections by risk level and action",
    ["risk_level", "action"],
    registry=REGISTRY,
)

budget_exceeded_total = Counter(
    "llmgw_budget_exceeded_total",
    "Requests denied due to budget or rate limit",
    ["reason"],
    registry=REGISTRY,
)

judge_scores = Histogram(
    "llmgw_judge_score",
    "LLM-as-judge quality scores for small-tier responses",
    ["model"],
    buckets=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    registry=REGISTRY,
)

judge_underrouted_total = Counter(
    "llmgw_judge_underrouted_total",
    "Requests flagged by LLM-as-judge as potentially underrouted (score < 6)",
    ["model"],
    registry=REGISTRY,
)

user_feedback_total = Counter(
    "llmgw_user_feedback_total",
    "User feedback submissions by rating bucket",
    ["rating"],
    registry=REGISTRY,
)

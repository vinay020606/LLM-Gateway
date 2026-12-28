from pydantic import BaseModel, Field
from typing import Any, Optional, List
from enum import Enum


class RoutingTier(str, Enum):
    SMALL = "small"
    MEDIUM = "medium"
    LARGE = "large"
    SPECIALIZED = "specialized"


class RoutingMethod(int, Enum):
    SEMANTIC_CACHE = 1
    SMALL_CLOUD = 3
    MEDIUM_CLOUD = 4
    SPECIALIZED = 5
    LARGE_CLOUD = 6


class Message(BaseModel):
    role: str
    content: str | list[dict]


class ChatCompletionRequest(BaseModel):
    model: str = "auto"
    messages: list[Message]
    stream: bool = False
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    tools: Optional[list[dict]] = None
    response_format: Optional[dict] = None

    # Gateway extensions
    user_id: Optional[str] = Field(None, alias="x_user_id")
    session_id: Optional[str] = Field(None, alias="x_session_id")
    tag: Optional[str] = Field(None, alias="x_tag")
    latency_critical: bool = Field(False, alias="x_latency_critical")

    class Config:
        populate_by_name = True


class ClassifierResult(BaseModel):
    original_tokens: int
    feature_scores: dict[str, float]
    composite_score: float
    tier: RoutingTier
    latency_ms: float


class OptimizationResult(BaseModel):
    compressed_messages: list[Message]
    original_tokens: int
    compressed_tokens: int
    compression_ratio: float
    techniques_applied: list[str]


class RoutingDecision(BaseModel):
    method: RoutingMethod
    provider: str
    model_id: str
    tier: RoutingTier
    cache_hit: bool = False
    cache_level: Optional[str] = None
    rules_applied: list[str] = []


class TraceRecord(BaseModel):
    trace_id: Optional[str] = None
    session_id: Optional[str] = None
    user_id: Optional[str] = None
    tag: Optional[str] = None

    # Classifier
    original_tokens: int = 0
    composite_score: float = 0
    tier: str = ""
    classifier_latency_ms: int = 0

    # Optimization
    compressed_tokens: int = 0
    techniques_applied: list[str] = []
    compression_ratio: float = 1.0

    # Routing
    method: int = 0
    provider: str = ""
    model: str = ""
    cache_hit: bool = False
    cache_level: Optional[str] = None

    # Execution
    prompt_tokens: int = 0
    completion_tokens: int = 0
    ttft_ms: int = 0
    total_latency_ms: int = 0
    finish_reason: str = ""
    error: Optional[str] = None

    # Cost
    actual_usd: float = 0.0
    projected_usd: float = 0.0
    saved_usd: float = 0.0

    # Security
    injection_detected: bool = False
    injection_risk: str = "none"

    # Budget
    budget_remaining_usd: Optional[float] = None

    # Quality (LLM-as-judge)
    judge_score: Optional[float] = None
    judge_flagged: bool = False

    # Distributed tracing
    parent_trace_id: Optional[str] = None

    # Payload storage (None when PII detected — stored masked otherwise)
    prompt_payload: Optional[list] = None
    response_payload: Optional[str] = None
    compressed_prompt_payload: Optional[list] = None
    pii_in_payload: bool = False

    # Latency breakdown
    cache_lookup_ms: int = 0
    optimizer_ms: int = 0


class FeedbackRequest(BaseModel):
    trace_id: str
    rating: int = Field(..., ge=1, le=5)
    comment: Optional[str] = None


class ApiKeyCreateRequest(BaseModel):
    description: str = ""

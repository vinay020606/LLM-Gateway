from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    app_env: str = "development"
    log_level: str = "INFO"
    gateway_port: int = 8080

    # Providers
    anthropic_api_key: str = ""
    openai_api_key: str = ""
    gemini_api_key: str = ""
    mistral_api_key: str = ""

    # Database
    database_url: str = "postgresql://llmgw:llmgw@localhost:5432/llmgateway"

    # Redis
    redis_url: str = "redis://localhost:6379/0"

    # Cache
    semantic_cache_threshold: float = 0.95
    exact_cache_ttl_seconds: int = 3600
    semantic_cache_ttl_seconds: int = 7200

    # Authentication (opt-in — set to true once api_keys table is seeded)
    auth_enabled: bool = False

    # Budget + rate limiting
    default_user_budget_usd: float = 5.0
    budget_enforcement_enabled: bool = True
    rpm_limit: int = 60

    # Token optimization thresholds
    compression_trigger_ratio: float = 0.70
    dedup_similarity_threshold: float = 0.90
    sliding_window_trigger_turns: int = 8
    sliding_window_keep_turns: int = 4
    sliding_window_re_summarize_turns: int = 6  # re-summarize when this many unsummarized turns accumulate

    class Config:
        env_file = ".env"
        case_sensitive = False


@lru_cache
def get_settings() -> Settings:
    return Settings()

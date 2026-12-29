from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):

    # OpenAI
    openai_api_key: str
    openai_model: str = "gpt-4.1-mini"
    embedding_model: str = "text-embedding-3-small"

    # Qdrant
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "legal_baseline"
    qdrant_advanced_collection: str = "legal_advanced"
    qdrant_hybrid_collection: str = "legal_hybrid"

    # Retrieval
    rerank_score_threshold: float = -5.5

    # Redis
    redis_url: str = "redis://localhost:6379/0"

    # Caching
    cache_enabled: bool = True
    embedding_cache_ttl: int = 86400
    retrieval_cache_ttl: int = 3600
    answer_cache_ttl: int = 900

    # Cache versioning
    cache_version: str = "v1"
    document_version: str = "v1"
    prompt_version: str = "v1"

    # Rate limiting
    rate_limit_enabled: bool = True
    rate_limit_requests: int = 10
    rate_limit_window_seconds: int = 60

    # Optional Langfuse observability
    langfuse_enabled: bool = False
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    OPENAI_API_KEY: str = ""
    DATABASE_URL: str = "postgresql+asyncpg://estimator:estimator@localhost:5432/estimator"
    API_URL: str = "http://localhost:8000"
    LOGFIRE_TOKEN: str = ""  # empty = traces stay local

    # Retrieval: hybrid search (vector + full text, fused with RRF) reranked by a cross-encoder
    RECALL_K: int = 50  # candidates per branch before fusing/reranking
    RRF_K: int = 60  # RRF smoothing constant
    RERANKER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Specialists (the LLM steps inside the agents)
    AGENT_MODEL: str = "gpt-5-mini"  # cheap for development; gpt-5 for the real runs
    AGENT_REASONING_EFFORT: str = "medium"

    # Supervisor
    SUPERVISOR_MODEL: str = "gpt-5-mini"  # it only picks the next agent: a small model is enough
    SUPERVISOR_MAX_STEPS: int = 8  # brake against routing loops (4 agents + margin)

    # Human in the loop: pause for review if any of these is crossed
    HITL_CONFIDENCE_THRESHOLD: float = 0.6
    HITL_MIN_GROUNDED_RATIO: float = 0.5  # share of components with a historical reference
    HITL_MAX_REFERENCE_SPREAD: float = 3.0  # max/min hours among a component's references


@lru_cache
def get_settings() -> Settings:
    return Settings()

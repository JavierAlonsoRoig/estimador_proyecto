from pydantic_settings import BaseSettings
from functools import lru_cache

class Settings(BaseSettings):
    OPENAI_API_KEY: str = ''
    ANTHROPIC_API_KEY: str = ''
    LLM_PROVIDER: str = "anthropic" #"openai"
    LLM_MODEL: str = "claude-haiku-4-5" #"gpt-4o-mini"
    APP_ENV: str = "development"
    LOG_LEVEL: str = "DEBUG"
    API_URL: str = "http://localhost:8000"
    MAX_TURNS: int = 6
    DATABASE_URL: str = "postgresql+asyncpg://estimator:estimator@localhost:5432/estimator"
     # Retrieval (session 10)
    SEARCH_MODE: str = "hybrid"   # "vector" | "hybrid"
    RECALL_K: int = 50            # candidates per branch before fusing/reranking
    RRF_K: int = 60               # RRF smoothing constant
    
    RERANK_ENABLED: bool = False  # cross-encoder second stage on/off
    RERANKER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Generation (session 11)
    GENERATION_MODEL: str = "gpt-4.1-mini"  # OpenAI model with Structured Outputs support
    CONTEXT_TOP_K: int = 8                  # chunks passed to the generator
    
    JUDGE_MODEL: str = "gpt-4.1"  # RAGAS judge: stronger than, and different from, the generator


        # Agent (session 12)
    AGENT_MODEL: str = "gpt-5-mini"          # debug the loop cheaply; switch to gpt-5 for the real run
    AGENT_REASONING_EFFORT: str = "medium"
    AGENT_MAX_ITERATIONS: int = 10           # safety stop, on top of the loop's natural exit

    LOGFIRE_TOKEN: str = ""

        # Supervisor multi-agent graph (session 14)
    SUPERVISOR_MODEL: str = "gpt-5-mini"        # the router only picks the next agent: a small model is enough
    SUPERVISOR_MAX_STEPS: int = 8               # brake against routing loops (4 agents + margin)
    HITL_CONFIDENCE_THRESHOLD: float = 0.6      # pause for human review below this confidence
    HITL_MIN_GROUNDED_RATIO: float = 0.5        # pause if fewer components than this have a reference
    HITL_MAX_REFERENCE_SPREAD: float = 3.0      # pause if a component's references differ more than this factor



    class Config:
        env_file = ".env"

@lru_cache
def get_settings() -> Settings:
    return Settings()

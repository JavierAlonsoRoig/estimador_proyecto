"""Runtime dependencies of the graph nodes (LangGraph context_schema)."""

from dataclasses import dataclass

from openai import AsyncOpenAI
from sqlalchemy.ext.asyncio import AsyncSession

from app.embedding_pipeline.embedder import OpenAIEmbedder
from app.retrieval.reranker import CrossEncoderReranker


@dataclass(frozen=True)
class GraphContext:
    """Passed per run, never stored in the state: connections and clients can't be checkpointed."""

    session: AsyncSession
    embedder: OpenAIEmbedder
    reranker: CrossEncoderReranker
    llm: AsyncOpenAI
    model: str  # model of the specialists; the supervisor uses settings.SUPERVISOR_MODEL
    reasoning_effort: str

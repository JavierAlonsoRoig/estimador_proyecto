"""POST /graph/estimate: run the estimation graph on a meeting transcript."""

from typing import Literal

import logfire
import structlog
from fastapi import APIRouter, Depends, HTTPException, Request, status
from openai import AsyncOpenAI, OpenAIError
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db import get_session
from app.embedding_pipeline.embedder import OpenAIEmbedder
from app.embedding_pipeline.router import get_embedder
from app.graph.nodes import GraphContext
from app.retrieval.reranker import CrossEncoderReranker, get_reranker

logger = structlog.get_logger(__name__)

router = APIRouter()


class GraphEstimateRequest(BaseModel):
    transcript: str = Field(min_length=50, description="Raw transcript of the discovery meeting")
    model: Literal["gpt-5", "gpt-5-mini"] | None = None
    reasoning_effort: Literal["minimal", "low", "medium", "high"] | None = None


class GraphEstimateResponse(BaseModel):
    estimation_id: str  # also the checkpointer thread_id: the run's saved state can be looked up with it
    status: Literal["validated", "needs_review"]
    estimate: dict


@router.post("/estimate", response_model=GraphEstimateResponse)
async def graph_estimate(
    payload: GraphEstimateRequest,
    request: Request,
    session: AsyncSession = Depends(get_session),
    embedder: OpenAIEmbedder = Depends(get_embedder),
    reranker: CrossEncoderReranker = Depends(get_reranker),
):
    settings = get_settings()
    request_id = structlog.contextvars.get_contextvars().get("request_id", "")
    # One run = one thread. Never reuse a thread_id: the accumulators would add this run's
    # matches and errors to the previous run's.
    estimation_id = f"estimation-{request_id}"
    context = GraphContext(
        session=session,
        embedder=embedder,
        reranker=reranker,
        llm=AsyncOpenAI(api_key=settings.OPENAI_API_KEY),
        model=payload.model or settings.AGENT_MODEL,
        reasoning_effort=payload.reasoning_effort or settings.AGENT_REASONING_EFFORT,
    )
    config = {"configurable": {"thread_id": estimation_id}}
    graph = request.app.state.graph  # compiled once at startup, with the Postgres checkpointer

    try:
        with logfire.span("estimation graph api", thread_id=estimation_id, model=context.model):
            result = await graph.ainvoke({"transcript": payload.transcript}, config, context=context)
    except OpenAIError:
        logger.exception("graph_estimate_failed", estimation_id=estimation_id)
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail="Estimation graph failed")

    return GraphEstimateResponse(estimation_id=estimation_id, status=result["status"], estimate=result["estimate"])
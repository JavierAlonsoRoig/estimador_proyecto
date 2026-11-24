"""POST /agent/estimate: run the estimation agent on a meeting transcript."""

from typing import Any, Literal

import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from openai import OpenAIError
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.loop import AgentStep, run_agent
from app.agent.tools import ToolExecutor
from app.db import get_session
from app.embedding_pipeline.embedder import OpenAIEmbedder
from app.embedding_pipeline.router import get_embedder
from app.retrieval.reranker import CrossEncoderReranker, get_reranker

logger = structlog.get_logger(__name__)

router = APIRouter()


class AgentEstimateRequest(BaseModel):
    transcript: str = Field(min_length=50, description="Raw transcript of the discovery meeting")
    # None = use settings.AGENT_MODEL / AGENT_REASONING_EFFORT
    model: Literal["gpt-5", "gpt-5-mini"] | None = None
    reasoning_effort: Literal["minimal", "low", "medium", "high"] | None = None


class AgentEstimateResponse(BaseModel):
    request_id: str
    model: str
    reasoning_effort: str
    # "completed" = the model answered; "max_iterations" = safety stop, final_answer is null
    stop_reason: str
    final_answer: str | None
    # Output of the last calculate_estimate call: deterministic numbers, not LLM text
    estimate: dict[str, Any] | None
    steps: list[AgentStep]
    usage: dict[str, int]
    duration_ms: float


@router.post("/estimate", response_model=AgentEstimateResponse)
async def agent_estimate(
    request: AgentEstimateRequest,
    session: AsyncSession = Depends(get_session),
    embedder: OpenAIEmbedder = Depends(get_embedder),
    reranker: CrossEncoderReranker = Depends(get_reranker),
):
    executor = ToolExecutor(session, embedder, reranker)
    try:
        run = await run_agent(
            request.transcript,
            executor,
            model=request.model,
            reasoning_effort=request.reasoning_effort,
        )
    except OpenAIError:
        logger.exception("agent_estimate_failed")
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail="Agent run failed")

    return AgentEstimateResponse(
        request_id=structlog.contextvars.get_contextvars().get("request_id", ""),
        model=run.model,
        reasoning_effort=run.reasoning_effort,
        stop_reason=run.stop_reason,
        final_answer=run.final_answer,
        estimate=run.estimate,
        steps=run.steps,
        usage=run.usage,
        duration_ms=run.duration_ms,
    )
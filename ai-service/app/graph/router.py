"""Supervisor graph over HTTP: start a run, resume it with a human decision, or look it up."""

from typing import Any, Literal

import logfire
import structlog
from fastapi import APIRouter, Depends, HTTPException, Request, status
from langgraph.types import Command
from openai import AsyncOpenAI, OpenAIError
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db import get_session
from app.embedding_pipeline.embedder import OpenAIEmbedder
from app.embedding_pipeline.router import get_embedder
from app.graph.context import GraphContext
from app.retrieval.reranker import CrossEncoderReranker, get_reranker

logger = structlog.get_logger(__name__)

router = APIRouter()


class SupervisorEstimateRequest(BaseModel):
    transcript: str = Field(min_length=50, description="Raw transcript of the discovery meeting")
    model: Literal["gpt-5.4", "gpt-5.4-mini"] | None = None
    reasoning_effort: Literal["minimal", "low", "medium", "high"] | None = None


class HumanDecision(BaseModel):
    action: Literal["approve", "adjust", "reject"]
    # Only for "adjust": component name -> hours set by the reviewer
    hours_overrides: dict[str, float] | None = None
    note: str | None = None


class SupervisorEstimateResponse(BaseModel):
    estimation_id: str  # also the checkpointer thread_id
    status: Literal["validated", "needs_review", "rejected", "awaiting_human_review"]
    estimate: dict[str, Any] | None  # the final estimate; null while awaiting review
    pending_review: dict[str, Any] | None  # what the reviewer must look at (reasons, confidence, draft estimate)
    routing_history: list[dict[str, Any]]  # every supervisor decision with its reason


def _context(payload_model: str | None, payload_effort: str | None, session, embedder, reranker) -> GraphContext:
    settings = get_settings()
    return GraphContext(
        session=session,
        embedder=embedder,
        reranker=reranker,
        llm=AsyncOpenAI(api_key=settings.OPENAI_API_KEY),
        model=payload_model or settings.AGENT_MODEL,
        reasoning_effort=payload_effort or settings.AGENT_REASONING_EFFORT,
    )


async def _current_response(graph, config: dict, estimation_id: str) -> SupervisorEstimateResponse:
    """Read the run's state from the checkpoint and map it to the contract."""
    snapshot = await graph.aget_state(config)
    values = snapshot.values
    pending = [interrupt.value for task in snapshot.tasks for interrupt in task.interrupts]
    if snapshot.next and pending:  # paused at the human gate
        return SupervisorEstimateResponse(
            estimation_id=estimation_id,
            status="awaiting_human_review",
            estimate=None,
            pending_review=pending[0],
            routing_history=values.get("routing_history", []),
        )
    return SupervisorEstimateResponse(
        estimation_id=estimation_id,
        status=values.get("status") or "needs_review",
        estimate=values.get("estimate"),
        pending_review=None,
        routing_history=values.get("routing_history", []),
    )


@router.post("/estimate", response_model=SupervisorEstimateResponse)
async def start_estimate(
    payload: SupervisorEstimateRequest,
    request: Request,
    session: AsyncSession = Depends(get_session),
    embedder: OpenAIEmbedder = Depends(get_embedder),
    reranker: CrossEncoderReranker = Depends(get_reranker),
):
    request_id = structlog.contextvars.get_contextvars().get("request_id", "")
    estimation_id = f"s14-estimation-{request_id}"  # one run = one thread, never reused
    config = {"configurable": {"thread_id": estimation_id}}
    graph = request.app.state.supervisor_graph
    context = _context(payload.model, payload.reasoning_effort, session, embedder, reranker)

    try:
        with logfire.span("supervisor api start", thread_id=estimation_id):
            # Returns when the graph ends OR when it pauses at interrupt(): either way, the checkpoint knows which
            await graph.ainvoke({"transcript": payload.transcript}, config, context=context)
    except OpenAIError:
        logger.exception("supervisor_estimate_failed", estimation_id=estimation_id)
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail="Supervisor graph failed")
    return await _current_response(graph, config, estimation_id)


@router.post("/estimate/{estimation_id}/resume", response_model=SupervisorEstimateResponse)
async def resume_estimate(
    estimation_id: str,
    decision: HumanDecision,
    request: Request,
    session: AsyncSession = Depends(get_session),
    embedder: OpenAIEmbedder = Depends(get_embedder),
    reranker: CrossEncoderReranker = Depends(get_reranker),
):
    config = {"configurable": {"thread_id": estimation_id}}
    graph = request.app.state.supervisor_graph
    snapshot = await graph.aget_state(config)
    if not snapshot.values:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Unknown estimation_id")
    if not snapshot.next:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="This estimation is not awaiting review")

    context = _context(None, None, session, embedder, reranker)
    try:
        with logfire.span("supervisor api resume", thread_id=estimation_id, action=decision.action):
            # Same thread_id + Command(resume=...): the gate re-runs and interrupt() returns this decision
            await graph.ainvoke(Command(resume=decision.model_dump()), config, context=context)
    except OpenAIError:
        logger.exception("supervisor_resume_failed", estimation_id=estimation_id)
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail="Supervisor graph failed")
    return await _current_response(graph, config, estimation_id)


@router.get("/estimate/{estimation_id}", response_model=SupervisorEstimateResponse)
async def get_estimate(estimation_id: str, request: Request):
    graph = request.app.state.supervisor_graph
    config = {"configurable": {"thread_id": estimation_id}}
    if not (await graph.aget_state(config)).values:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Unknown estimation_id")
    return await _current_response(graph, config, estimation_id)
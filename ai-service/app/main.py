"""FastAPI app: budget ingestion + the supervisor multi-agent estimation graph."""

from contextlib import asynccontextmanager
from uuid import uuid4

import structlog
from fastapi import FastAPI, Request,Depends
from app.security import verify_service_token

from app.embedding_pipeline.router import router as embeddings_router
from app.graph.build import build_supervisor_graph
from app.graph.checkpointer import open_checkpointer
from app.graph.router import router as supervisor_router
from app.observability import configure_observability


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Runs once at startup (before yield) and once at shutdown (after yield)
    configure_observability()
    async with open_checkpointer() as checkpointer:
        # Compiled once; every request is a separate run thanks to its own thread_id
        app.state.supervisor_graph = build_supervisor_graph(checkpointer)
        yield


app = FastAPI(
    title="Estimador AI",
    description="Software effort estimation with a supervisor multi-agent graph and human review",
    version="0.14.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def bind_request_id(request: Request, call_next):
    # Every log line emitted while serving this request carries the same request_id
    request_id = request.headers.get("X-Request-ID") or uuid4().hex
    structlog.contextvars.clear_contextvars()
    structlog.contextvars.bind_contextvars(request_id=request_id)
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    return response

# Every AI endpoint requires the service token; /health stays open for the Docker healthcheck
protected = [Depends(verify_service_token)]

app.include_router(embeddings_router, prefix="/embeddings", tags=["embeddings"], dependencies=protected)
app.include_router(supervisor_router, prefix="/supervisor", tags=["supervisor"], dependencies=protected)


@app.get("/health")
async def health():
    return {"status": "healthy"}

from fastapi import FastAPI
from app.routers import estimations, sessions
from app.embedding_pipeline.router import router as embeddings_router
from app.embedding_pipeline.search import router as search_router
from app.generation.router import router as rag_router
from app.agent.router import router as agent_router
from uuid import uuid4
from contextlib import asynccontextmanager

from app.graph.build import build_graph
from app.graph.checkpointer import open_checkpointer
from app.graph.router import router as graph_router
from app.observability import configure_observability
from app.graph.supervisor.build import build_supervisor_graph
from app.graph.supervisor.router import router as supervisor_router
import structlog
from fastapi import Request


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Runs once at startup (before yield) and once at shutdown (after yield)
    configure_observability()
    async with open_checkpointer() as checkpointer:
        app.state.graph = build_graph(checkpointer)
        app.state.supervisor_graph = build_supervisor_graph(checkpointer)  # same Postgres checkpointer
        yield


app = FastAPI(
    title="Estimador CAG",
    description="Sistema de estimación de software con arquitectura CAG",
    version="0.1.0",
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


app.include_router(estimations.router)
app.include_router(sessions.router)
app.include_router(embeddings_router, prefix="/embeddings", tags=["embeddings"])
app.include_router(search_router, tags=["embeddings"])
app.include_router(agent_router, prefix="/agent", tags=["agent"])
app.include_router(graph_router, prefix="/graph", tags=["graph"])
app.include_router(rag_router, prefix="/rag", tags=["rag"])
app.include_router(supervisor_router, prefix="/supervisor", tags=["supervisor"])

@app.get("/health")
async def health():
    return {"status": "healthy"}


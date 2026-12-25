"""LangGraph checkpointer on the project's Postgres (same database as the embeddings)."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from app.config import get_settings


def checkpointer_url() -> str:
    # The app talks to Postgres through asyncpg; the checkpointer uses psycopg, which wants a plain URL
    return get_settings().DATABASE_URL.replace("postgresql+asyncpg://", "postgresql://", 1)


@asynccontextmanager
async def open_checkpointer() -> AsyncIterator[AsyncPostgresSaver]:
    async with AsyncPostgresSaver.from_conn_string(checkpointer_url()) as checkpointer:
        await checkpointer.setup()  # creates its tables the first time; a no-op afterwards
        yield checkpointer
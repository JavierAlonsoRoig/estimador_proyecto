"""Logfire setup: traces for the graph nodes and the OpenAI calls."""

import warnings

import logfire

from app.config import get_settings


def configure_observability() -> None:
    # The token comes from .env (LOGFIRE_TOKEN). The logfire CLI login can't store credentials on
    # WSL (no OS keyring), so we don't rely on it. No token = nothing is sent.
    token = get_settings().LOGFIRE_TOKEN or None
    logfire.configure(service_name="estimador-ai", token=token, send_to_logfire="if-token-present")
    # One child span per OpenAI call (Responses API and embeddings), with model and token usage
    logfire.instrument_openai()
    # Logfire serialises parsed responses (responses.parse); pydantic complains about the generic
    # output type. Harmless noise: the trace is correct.
    warnings.filterwarnings("ignore", message="Pydantic serializer warnings", category=UserWarning)

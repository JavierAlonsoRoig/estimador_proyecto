"""Least privilege: which agent may call which tool. Checked BEFORE every call, and audited."""

from collections.abc import Awaitable, Callable
from typing import Any

import logfire
import structlog

from app.graph.context import GraphContext
from app.graph.tools import calculate_estimate, search_budgets, validate_estimate

logger = structlog.get_logger(__name__)

AGENT_TOOL_GRANTS: dict[str, set[str]] = {
    "supervisor": set(),  # only routes
    "requirements_extractor": set(),  # only the model, no business tools
    "budget_searcher": {"search_budgets"},
    "estimate_generator": {"calculate_estimate"},
    "coherence_validator": {"validate_estimate"},
}


class PrivilegeViolation(Exception):
    """An agent tried to call a tool outside its grant."""


async def _search_budgets(context: GraphContext, arguments: dict[str, Any]) -> dict[str, Any]:
    return await search_budgets(
        context.session, context.embedder, context.reranker, arguments["query"], arguments.get("filters")
    )


async def _calculate_estimate(context: GraphContext, arguments: dict[str, Any]) -> dict[str, Any]:
    return calculate_estimate(arguments["components"])


async def _validate_estimate(context: GraphContext, arguments: dict[str, Any]) -> dict[str, Any]:
    return validate_estimate(arguments["estimate"], arguments["budget_matches"])


# The only way an agent reaches a tool: by name, through guarded_dispatch
TOOL_REGISTRY: dict[str, Callable[[GraphContext, dict[str, Any]], Awaitable[dict[str, Any]]]] = {
    "search_budgets": _search_budgets,
    "calculate_estimate": _calculate_estimate,
    "validate_estimate": _validate_estimate,
}


def verify_tool_grants() -> None:
    """Fail at startup if a grant names a tool that doesn't exist (a typo would silently deny it)."""
    for agent, tools in AGENT_TOOL_GRANTS.items():
        unknown = tools - TOOL_REGISTRY.keys()
        if unknown:
            raise RuntimeError(f"Agent '{agent}' is granted unknown tools: {unknown}")


async def guarded_dispatch(
    agent: str, tool: str, arguments: dict[str, Any], context: GraphContext
) -> dict[str, Any]:
    """Check the grant, then run the tool. A denied call never reaches the tool."""
    if tool not in AGENT_TOOL_GRANTS.get(agent, set()):  # unknown agent = no tools (fail closed)
        logger.warning("agent_action", agent=agent, action=f"tool:{tool}", outcome="denied")
        raise PrivilegeViolation(f"agent '{agent}' is not allowed to call '{tool}'")
    with logfire.span("tool {tool}", tool=tool, agent=agent):
        result = await TOOL_REGISTRY[tool](context, arguments)
    logger.info("agent_action", agent=agent, action=f"tool:{tool}", outcome="ok")
    return result
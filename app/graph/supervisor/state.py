"""State of the supervisor graph: the session 13 state plus routing, validation and human review."""

import operator
from typing import Annotated, TypedDict

from app.graph.state import EstimationState


class RoutingDecision(TypedDict):
    step: int
    next_agent: str  # an agent name or "finish"
    reason: str
    source: str  # "llm" (the model chose) | "fallback" (a brake overrode it) | "limit" (step budget)


class AgentAction(TypedDict):
    agent: str
    action: str  # "tool:search_budgets", "llm:extract_requirements"...
    outcome: str  # "ok" | "denied" | "error"
    summary: str


# Inherits transcript, requirements, components, budget_matches[+], estimate, status, errors[+]
class SupervisorState(EstimationState, total=False):
    validation: dict | None  # facts written by coherence_validator (issues, grounded ratio...)
    confidence: float | None  # deterministic, computed by validate_estimate
    supervisor_steps: int
    # Accumulators: every agent and every routing decision adds a row, nobody overwrites them
    completed_agents: Annotated[list[str], operator.add]
    routing_history: Annotated[list[RoutingDecision], operator.add]
    agent_actions: Annotated[list[AgentAction], operator.add]
    review: dict | None  # {"triggered": bool, "reasons": [...]}, written by the human gate
    human_decision: dict | None  # what the reviewer decided: approve / adjust / reject
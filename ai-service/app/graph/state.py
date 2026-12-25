"""State shared by every node of the supervisor graph.

EstimationState holds the domain data (what is being estimated). SupervisorState extends it with
the coordination data (who routed where, who did what, what the human decided).
"""

import operator
from typing import Annotated, Literal, TypedDict


class Component(TypedDict):
    name: str
    category: str
    search_query: str  # short English query for the historical budgets search
    requirements: list[str]  # the requirements grouped into this component


class BudgetMatch(TypedDict):
    component: str  # name of OUR component this historical item was found for
    chunk_id: str
    budget_id: str
    reference_component: str  # name of the historical component
    description: str
    estimated_hours: float
    relevance: str  # strong | partial | weak: label from the cross-encoder score
    relevance_score: float


class RoutingDecision(TypedDict):
    step: int
    next_agent: str  # an agent name or "finish"
    reason: str
    source: str  # "llm" (the model chose) | "fallback" (a brake overrode it) | "limit" (step budget)


class AgentAction(TypedDict):
    agent: str
    action: str  # "tool:search_budgets", "llm:extract_requirements", "review:approve"...
    outcome: str  # "ok" | "denied" | "error"
    summary: str


class EstimationState(TypedDict):
    transcript: str
    requirements: list[str]
    components: list[Component]
    # Accumulator: each search appends its matches instead of replacing the previous ones
    budget_matches: Annotated[list[BudgetMatch], operator.add]
    estimate: dict | None
    status: Literal["validated", "needs_review", "rejected"] | None
    # Accumulator: any node can report a problem without erasing the others'
    errors: Annotated[list[str], operator.add]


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

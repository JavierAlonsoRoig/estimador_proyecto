"""State shared by the nodes of the estimation graph."""

import operator
from typing import Annotated, Literal, TypedDict

status: Literal["validated", "needs_review", "rejected"] | None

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
    relevance: str  # strong | partial | weak: cross-encoder hint from session 12
    relevance_score: float


class EstimationState(TypedDict):
    transcript: str
    requirements: list[str]
    components: list[Component]
    # Accumulator: each search appends its matches instead of replacing the previous ones
    budget_matches: Annotated[list[BudgetMatch], operator.add]
    estimate: dict | None
    status: Literal["validated", "needs_review"] | None
    # Accumulator: any node can report a problem without erasing the others'
    errors: Annotated[list[str], operator.add]
"""Nodes of the estimation graph. Each one reads the state and returns only what changes."""

from dataclasses import dataclass
from typing import Literal, TypeVar

import logfire
import structlog
from langgraph.runtime import Runtime
from openai import AsyncOpenAI
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.tools import calculate_estimate
from app.agent.tools import search_budgets as search_budget_items
from app.embedding_pipeline.embedder import OpenAIEmbedder
from app.graph.prompts import (
    CLASSIFY_COMPONENTS_PROMPT,
    EXTRACT_REQUIREMENTS_PROMPT,
    SELECT_REFERENCES_PROMPT,
)
from app.graph.state import BudgetMatch, Component, EstimationState
from app.retrieval.reranker import CrossEncoderReranker

logger = structlog.get_logger(__name__)


@dataclass(frozen=True)
class GraphContext:
    """Dependencies of the nodes. Not part of the state: they can't be checkpointed."""

    session: AsyncSession
    embedder: OpenAIEmbedder
    reranker: CrossEncoderReranker
    llm: AsyncOpenAI
    model: str
    reasoning_effort: str


# --- Structured outputs of the LLM calls ---

Category = Literal["backend", "integration", "mobile", "frontend", "analytics", "infrastructure", "other"]


class RequirementList(BaseModel):
    requirements: list[str]


class ComponentDraft(BaseModel):
    name: str
    category: Category
    search_query: str
    requirements: list[str]


class ComponentPlan(BaseModel):
    components: list[ComponentDraft]


class ReferenceSelection(BaseModel):
    component: str
    source_ids: list[str] = Field(description='Bare ids of the chosen historical items, e.g. ["23", "27"]')
    reason: str


class ReferenceSelections(BaseModel):
    selections: list[ReferenceSelection]


ParsedT = TypeVar("ParsedT", bound=BaseModel)


async def _parse(context: GraphContext, instructions: str, user_input: str, text_format: type[ParsedT]) -> ParsedT:
    response = await context.llm.responses.parse(
        model=context.model,
        reasoning={"effort": context.reasoning_effort},
        instructions=instructions,
        input=user_input,
        text_format=text_format,
    )
    if response.output_parsed is None:
        raise ValueError(f"LLM returned no {text_format.__name__}")
    logger.info(
        "graph_llm_call",
        schema=text_format.__name__,
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
    )
    logfire.info(
        "graph_llm_call",
        schema=text_format.__name__,
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
    )
    return response.output_parsed


# --- Nodes ---

@logfire.instrument("node extract_requirements", extract_args=False)
async def extract_requirements(state: EstimationState, runtime: Runtime[GraphContext]) -> dict:
    result = await _parse(runtime.context, EXTRACT_REQUIREMENTS_PROMPT, state["transcript"], RequirementList)
    logger.info("node_extract_requirements", requirements=len(result.requirements))
    return {"requirements": result.requirements}


@logfire.instrument("node classify_components", extract_args=False)
async def classify_components(state: EstimationState, runtime: Runtime[GraphContext]) -> dict:
    requirements_text = "\n".join(f"- {requirement}" for requirement in state["requirements"])
    plan = await _parse(runtime.context, CLASSIFY_COMPONENTS_PROMPT, requirements_text, ComponentPlan)
        
    # The LLM sometimes echoes the input format ("- requirement"); keep only the requirement text
    for draft in plan.components:
        draft.requirements = [requirement.strip().removeprefix("- ").strip() for requirement in draft.requirements]
    components: list[Component] = [draft.model_dump() for draft in plan.components]

    errors: list[str] = []
    assigned = {requirement for draft in plan.components for requirement in draft.requirements}
    missing = [requirement for requirement in state["requirements"] if requirement not in assigned]
    if missing:
        errors.append(f"classify_components: {len(missing)} requirements left out of every component: {missing}")

    logger.info("node_classify_components", components=[component["name"] for component in components])
    return {"components": components, "errors": errors}

@logfire.instrument("node search_budgets", extract_args=False)
async def search_budgets(state: EstimationState, runtime: Runtime[GraphContext]) -> dict:
    context = runtime.context
    matches: list[BudgetMatch] = []
    errors: list[str] = []
    # Sequential on purpose: one search after another. Parallelising it (Send API) is for the live session.
    for component in state["components"]:
        try:
            result = await search_budget_items(
                context.session, context.embedder, context.reranker, component["search_query"], None
            )
        except Exception as exc:  # noqa: BLE001 - one failed search shouldn't kill the whole estimate
            logger.exception("node_search_budgets_failed", component=component["name"])
            errors.append(f"search_budgets: search for '{component['name']}' failed: {type(exc).__name__}: {exc}")
            continue
        matches.extend(
            BudgetMatch(
                component=component["name"],
                chunk_id=item["id"],
                budget_id=item["budget_id"],
                reference_component=item["component"],
                description=item["description"],
                estimated_hours=float(item["estimated_hours"]),
                relevance=item["relevance"],
                relevance_score=item["relevance_score"],
            )
            for item in result["items"]
        )
    logger.info("node_search_budgets", components=len(state["components"]), matches=len(matches))
    # Partial update: the operator.add reducer appends these to whatever budget_matches already holds
    return {"budget_matches": matches, "errors": errors}


def _selection_input(state: EstimationState) -> str:
    blocks = []
    for component in state["components"]:
        candidates = [match for match in state["budget_matches"] if match["component"] == component["name"]]
        lines = [f'<component name="{component["name"]}" category="{component["category"]}">', "Requirements:"]
        lines += [f"- {requirement}" for requirement in component["requirements"]]
        lines.append("Historical items found:")
        lines += [
            f'- id={match["chunk_id"]} [{match["relevance"]} {match["relevance_score"]:.2f}] {match["budget_id"]} '
            f'"{match["reference_component"]}" ({match["estimated_hours"]}h): {match["description"]}'
            for match in candidates
        ] or ["- none"]
        lines.append("</component>")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)

@logfire.instrument("node generate_estimate", extract_args=False)
async def generate_estimate(state: EstimationState, runtime: Runtime[GraphContext]) -> dict:
    # The LLM only chooses ids; hours come from budget_matches and the maths from calculate_estimate
    selected = await _parse(runtime.context, SELECT_REFERENCES_PROMPT, _selection_input(state), ReferenceSelections)
    selection_by_component = {selection.component: selection for selection in selected.selections}

    errors: list[str] = []
    calculator_input = []
    for component in state["components"]:
        candidates = {match["chunk_id"]: match for match in state["budget_matches"] if match["component"] == component["name"]}
        selection = selection_by_component.get(component["name"])
        if selection is None:
            errors.append(f"generate_estimate: the LLM returned no selection for '{component['name']}'")
            chosen_ids: list[str] = []
        else:
            # The LLM sometimes echoes the input format ("id=23"); keep only the bare id
            cited_ids = [source_id.strip().removeprefix("id=") for source_id in selection.source_ids]
            chosen_ids = [source_id for source_id in cited_ids if source_id in candidates]
            unknown_ids = [source_id for source_id in cited_ids if source_id not in candidates]

            if unknown_ids:
                errors.append(
                    f"generate_estimate: '{component['name']}' cited ids not found for it (dropped): {unknown_ids}"
                )
        calculator_input.append(
            {
                "name": component["name"],
                "reference_amounts": [candidates[source_id]["estimated_hours"] for source_id in chosen_ids],
                "source_ids": chosen_ids,
            }
        )

    estimate = calculate_estimate(calculator_input)
    estimate["selections"] = [selection.model_dump() for selection in selected.selections]
    logger.info("node_generate_estimate", total_hours=estimate["total_hours"])
    return {"estimate": estimate, "errors": errors}

def build_calculator_input(
    state: EstimationState, selections: list[ReferenceSelection]
) -> tuple[list[dict], list[str]]:
    """Turn the ids the LLM chose into calculate_estimate input. Hours come from budget_matches, never from the LLM."""
    selection_by_component = {selection.component: selection for selection in selections}
    errors: list[str] = []
    calculator_input = []
    for component in state["components"]:
        candidates = {match["chunk_id"]: match for match in state["budget_matches"] if match["component"] == component["name"]}
        selection = selection_by_component.get(component["name"])
        if selection is None:
            errors.append(f"generate_estimate: the LLM returned no selection for '{component['name']}'")
            chosen_ids: list[str] = []
        else:
            # The LLM sometimes echoes the input format ("id=23"); keep only the bare id
            cited_ids = [source_id.strip().removeprefix("id=") for source_id in selection.source_ids]
            chosen_ids = [source_id for source_id in cited_ids if source_id in candidates]
            unknown_ids = [source_id for source_id in cited_ids if source_id not in candidates]
            if unknown_ids:
                errors.append(
                    f"generate_estimate: '{component['name']}' cited ids not found for it (dropped): {unknown_ids}"
                )
        calculator_input.append(
            {
                "name": component["name"],
                "reference_amounts": [candidates[source_id]["estimated_hours"] for source_id in chosen_ids],
                "source_ids": chosen_ids,
            }
        )
    return calculator_input, errors


@logfire.instrument("node validate_and_consolidate", extract_args=False)
def validate_and_consolidate(state: EstimationState) -> dict:
    estimate = state.get("estimate")
    if not estimate:
        return {"status": "needs_review", "errors": ["validate_and_consolidate: no estimate was produced"]}

    review_reasons: list[str] = list(estimate["warnings"])  # e.g. the same reference used twice
    unbudgeted = [component["name"] for component in estimate["components"] if component["unbudgeted"]]
    if unbudgeted:
        review_reasons.append(
            f"components without historical reference, need a manual estimate: {', '.join(unbudgeted)}"
        )
    review_reasons += state.get("errors", [])  # problems reported by earlier nodes

    status = "validated" if not review_reasons else "needs_review"
    logger.info("node_validate_and_consolidate", status=status, review_reasons=len(review_reasons))
    return {"status": status, "estimate": {**estimate, "status": status, "review_reasons": review_reasons}}
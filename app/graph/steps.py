"""LLM steps used by the specialists: structured outputs, and the code that keeps the LLM honest.

The LLM extracts, groups and chooses. It never produces a number: hours always come from the
historical budgets (budget_matches) and the maths from calculate_estimate.
"""

from typing import Literal, TypeVar

import logfire
import structlog
from pydantic import BaseModel, Field

from app.graph.context import GraphContext
from app.graph.prompts import CLASSIFY_COMPONENTS_PROMPT, EXTRACT_REQUIREMENTS_PROMPT
from app.graph.state import Component, EstimationState

logger = structlog.get_logger(__name__)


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


async def parse_structured(
    context: GraphContext, instructions: str, user_input: str, text_format: type[ParsedT]
) -> ParsedT:
    """One Responses API call with a Pydantic schema as the output format."""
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
    return response.output_parsed


# --- Requirements and components ---

@logfire.instrument("step extract_requirements", extract_args=False)
async def extract_requirements(context: GraphContext, transcript: str) -> list[str]:
    result = await parse_structured(context, EXTRACT_REQUIREMENTS_PROMPT, transcript, RequirementList)
    return result.requirements


@logfire.instrument("step classify_components", extract_args=False)
async def classify_components(context: GraphContext, requirements: list[str]) -> tuple[list[Component], list[str]]:
    requirements_text = "\n".join(f"- {requirement}" for requirement in requirements)
    plan = await parse_structured(context, CLASSIFY_COMPONENTS_PROMPT, requirements_text, ComponentPlan)

    # The LLM sometimes echoes the input format ("- requirement"); keep only the requirement text
    for draft in plan.components:
        draft.requirements = [requirement.strip().removeprefix("- ").strip() for requirement in draft.requirements]
    components: list[Component] = [draft.model_dump() for draft in plan.components]

    errors: list[str] = []
    assigned = {requirement for draft in plan.components for requirement in draft.requirements}
    missing = [requirement for requirement in requirements if requirement not in assigned]
    if missing:
        errors.append(f"classify_components: {len(missing)} requirements left out of every component: {missing}")
    return components, errors


# --- Reference selection ---

def selection_input(state: EstimationState) -> str:
    """What the LLM sees to choose references: each component with the historical items found for it."""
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
            errors.append(f"estimate_generator: the LLM returned no selection for '{component['name']}'")
            chosen_ids: list[str] = []
        else:
            # The LLM sometimes echoes the input format ("id=23"); keep only the bare id
            cited_ids = [source_id.strip().removeprefix("id=") for source_id in selection.source_ids]
            chosen_ids = [source_id for source_id in cited_ids if source_id in candidates]
            unknown_ids = [source_id for source_id in cited_ids if source_id not in candidates]
            if unknown_ids:
                errors.append(
                    f"estimate_generator: '{component['name']}' cited ids not found for it (dropped): {unknown_ids}"
                )
        calculator_input.append(
            {
                "name": component["name"],
                "reference_amounts": [candidates[source_id]["estimated_hours"] for source_id in chosen_ids],
                "source_ids": chosen_ids,
            }
        )
    return calculator_input, errors

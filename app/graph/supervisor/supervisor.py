"""The supervisor: an LLM proposes the next specialist; deterministic brakes decide if the choice stands."""

from typing import Literal

import logfire
import structlog
from langgraph.runtime import Runtime
from langgraph.types import Command
from pydantic import BaseModel, Field

from app.config import get_settings
from app.graph.nodes import GraphContext
from app.graph.supervisor.state import RoutingDecision, SupervisorState

logger = structlog.get_logger(__name__)

# Dependency ladder: the order the specialists naturally run in
AGENTS = ["requirements_extractor", "budget_searcher", "estimate_generator", "coherence_validator"]
# What must have run before each choice is legal
PREREQUISITE = {
    "requirements_extractor": None,
    "budget_searcher": "requirements_extractor",
    "estimate_generator": "budget_searcher",
    "coherence_validator": "estimate_generator",
    "finish": "coherence_validator",
}

SUPERVISOR_PROMPT = """\
You coordinate a team of specialists that estimate a software project from a meeting transcript. \
Given a summary of the shared state, decide which specialist acts next.

Specialists:
- requirements_extractor: turns the transcript into requirements and components. Needs: the transcript.
- budget_searcher: finds historical budget items for each component. Needs: components.
- estimate_generator: chooses references and computes the hours. Needs: the budget search done.
- coherence_validator: checks the estimate and computes its confidence. Needs: an estimate.
- finish: hand the result over for the final review. Needs: a validated estimate.

Each specialist acts once. Choose the next one whose needs are met, and explain your choice in one \
sentence based on the state.
"""


class SupervisorDecision(BaseModel):
    next_agent: Literal["requirements_extractor", "budget_searcher", "estimate_generator", "coherence_validator", "finish"]
    reason: str = Field(description="One sentence: why this specialist, based on the state")


def _summarise(state: SupervisorState) -> str:
    """Short factual digest of the state: the router decides on this, not on the whole state."""
    lines = [f"transcript: {len(state['transcript'])} characters"]
    if state.get("requirements"):
        lines.append(f"requirements: {len(state['requirements'])}")
    if state.get("components"):
        lines.append(f"components: {', '.join(component['name'] for component in state['components'])}")
    if "budget_searcher" in state.get("completed_agents", []):
        lines.append(f"budget matches: {len(state.get('budget_matches', []))}")
    if state.get("estimate"):
        estimate = state["estimate"]
        lines.append(f"estimate: {estimate['total_hours']}h, unbudgeted components: {sum(c['unbudgeted'] for c in estimate['components'])}")
    if state.get("validation"):
        lines.append(f"validation: confidence {state['confidence']}, {len(state['validation']['issues'])} issues")
    lines.append(f"specialists that already acted: {', '.join(state.get('completed_agents', [])) or 'none'}")
    return "\n".join(lines)


def _is_legal(target: str, completed: list[str]) -> bool:
    if target in completed:  # each specialist acts once
        return False
    prerequisite = PREREQUISITE[target]
    return prerequisite is None or prerequisite in completed


def _fallback(completed: list[str]) -> str:
    """The dependency ladder: first specialist that hasn't acted yet, else finish."""
    return next((agent for agent in AGENTS if agent not in completed), "finish")


async def _ask_router(context: GraphContext, state: SupervisorState) -> SupervisorDecision:
    response = await context.llm.responses.parse(
        model=get_settings().SUPERVISOR_MODEL,
        reasoning={"effort": "low"},  # picking among 5 options doesn't need deep reasoning
        instructions=SUPERVISOR_PROMPT,
        input=_summarise(state),
        text_format=SupervisorDecision,
    )
    if response.output_parsed is None:
        raise ValueError("router returned no decision")
    return response.output_parsed


@logfire.instrument("supervisor", extract_args=False)
async def supervisor(
    state: SupervisorState, runtime: Runtime[GraphContext]
) -> Command[Literal["requirements_extractor", "budget_searcher", "estimate_generator", "coherence_validator", "human_review_gate"]]:
    settings = get_settings()
    step = state.get("supervisor_steps", 0)
    completed = state.get("completed_agents", [])

    # Brake 1: step budget, against routing loops
    if step >= settings.SUPERVISOR_MAX_STEPS:
        target, reason, source = "finish", f"step budget of {settings.SUPERVISOR_MAX_STEPS} exhausted", "limit"
    else:
        try:
            decision = await _ask_router(runtime.context, state)
            target, reason, source = decision.next_agent, decision.reason, "llm"
        except Exception as exc:  # noqa: BLE001 - routing must survive an LLM outage
            # Brake 3: deterministic fallback
            target = _fallback(completed)
            reason, source = f"router failed ({type(exc).__name__}); followed the dependency ladder", "fallback"
        # Brake 2: legality guard
        if not _is_legal(target, completed):
            proposed, target = target, _fallback(completed)
            reason, source = f"router proposed '{proposed}', not legal now; overridden to '{target}'", "fallback"

    goto = "human_review_gate" if target == "finish" else target
    logfire.info("route step {step}: {next_agent}", step=step, next_agent=target, reason=reason, source=source)
    logger.info("supervisor_route", step=step, next_agent=target, source=source, reason=reason)
    # Command = control (goto) + state update in one return: the decision itself is written to the state
    return Command(
        goto=goto,
        update={
            "supervisor_steps": step + 1,
            "routing_history": [RoutingDecision(step=step, next_agent=target, reason=reason, source=source)],
        },
    )
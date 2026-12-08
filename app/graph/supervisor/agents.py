"""The four specialists. Each reads the state and returns a partial update.

They reuse the session 13 nodes and reach business tools ONLY through guarded_dispatch,
so each one can use just the tools it was granted.
"""

import logfire
import structlog
from langgraph.runtime import Runtime

from app.graph.nodes import (
    GraphContext,
    ReferenceSelections,
    _parse,
    _selection_input,
    build_calculator_input,
    classify_components,
    extract_requirements,
)
from app.graph.prompts import SELECT_REFERENCES_PROMPT
from app.graph.state import BudgetMatch
from app.graph.supervisor.privilege import PrivilegeViolation, guarded_dispatch
from app.graph.supervisor.state import AgentAction, SupervisorState

logger = structlog.get_logger(__name__)


def _action(agent: str, action: str, summary: str, outcome: str = "ok") -> AgentAction:
    return AgentAction(agent=agent, action=action, outcome=outcome, summary=summary)


@logfire.instrument("agent requirements_extractor", extract_args=False)
async def requirements_extractor(state: SupervisorState, runtime: Runtime[GraphContext]) -> dict:
    # Only the model: no business tool, so it never calls guarded_dispatch
    extracted = await extract_requirements(state, runtime)
    classified = await classify_components({**state, **extracted}, runtime)
    names = [component["name"] for component in classified["components"]]
    return {
        **extracted,  # requirements
        **classified,  # components, errors
        "completed_agents": ["requirements_extractor"],
        "agent_actions": [
            _action("requirements_extractor", "llm:extract_requirements", f"{len(extracted['requirements'])} requirements"),
            _action("requirements_extractor", "llm:classify_components", f"{len(names)} components: {', '.join(names)}"),
        ],
    }


@logfire.instrument("agent budget_searcher", extract_args=False)
async def budget_searcher(state: SupervisorState, runtime: Runtime[GraphContext]) -> dict:
    matches: list[BudgetMatch] = []
    errors: list[str] = []
    actions: list[AgentAction] = []
    for component in state["components"]:  # sequential, as in session 13
        try:
            result = await guarded_dispatch(
                "budget_searcher",
                "search_budgets",
                {"query": component["search_query"], "filters": None},
                runtime.context,
            )
        except PrivilegeViolation as exc:
            errors.append(f"budget_searcher: {exc}")
            actions.append(_action("budget_searcher", "tool:search_budgets", str(exc), outcome="denied"))
            continue
        except Exception as exc:  # noqa: BLE001 - one failed search shouldn't kill the whole estimate
            errors.append(f"budget_searcher: search for '{component['name']}' failed: {type(exc).__name__}: {exc}")
            actions.append(_action("budget_searcher", "tool:search_budgets", f"'{component['name']}' failed", outcome="error"))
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
        labels = [item["relevance"] for item in result["items"]]
        actions.append(
            _action(
                "budget_searcher",
                "tool:search_budgets",
                f"'{component['name']}': {len(labels)} items ({labels.count('strong')} strong, {labels.count('partial')} partial)",
            )
        )
    return {
        "budget_matches": matches,
        "errors": errors,
        # Mark that the agent ACTED, even if it found nothing: otherwise the router would send it back forever
        "completed_agents": ["budget_searcher"],
        "agent_actions": actions,
    }


@logfire.instrument("agent estimate_generator", extract_args=False)
async def estimate_generator(state: SupervisorState, runtime: Runtime[GraphContext]) -> dict:
    selected = await _parse(runtime.context, SELECT_REFERENCES_PROMPT, _selection_input(state), ReferenceSelections)
    calculator_input, errors = build_calculator_input(state, selected.selections)
    estimate = await guarded_dispatch(
        "estimate_generator", "calculate_estimate", {"components": calculator_input}, runtime.context
    )
    estimate["selections"] = [selection.model_dump() for selection in selected.selections]
    return {
        "estimate": estimate,
        "errors": errors,
        "completed_agents": ["estimate_generator"],
        "agent_actions": [
            _action("estimate_generator", "llm:select_references", f"{len(selected.selections)} selections"),
            _action("estimate_generator", "tool:calculate_estimate", estimate["summary"]),
        ],
    }


@logfire.instrument("agent coherence_validator", extract_args=False)
async def coherence_validator(state: SupervisorState, runtime: Runtime[GraphContext]) -> dict:
    validation = await guarded_dispatch(
        "coherence_validator",
        "validate_estimate",
        {"estimate": state["estimate"], "budget_matches": state["budget_matches"]},
        runtime.context,
    )
    return {
        "validation": validation,
        "confidence": validation["confidence"],
        "completed_agents": ["coherence_validator"],
        "agent_actions": [
            _action(
                "coherence_validator",
                "tool:validate_estimate",
                f"confidence={validation['confidence']} grounded={validation['grounded_ratio']} issues={len(validation['issues'])}",
            )
        ],
    }
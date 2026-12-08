"""Human in the loop: the trigger (pure), the gate (interrupt) and finalize (fold the human decision in)."""

import logfire
import structlog
from langgraph.types import interrupt

from app.config import get_settings
from app.graph.supervisor.state import AgentAction, SupervisorState

logger = structlog.get_logger(__name__)


def review_reasons(state: SupervisorState) -> list[str]:
    """Why this estimate needs a human. Pure: the gate re-runs on resume and must get the same answer."""
    settings = get_settings()
    validation = state.get("validation")
    if not state.get("estimate") or not validation:
        return ["no validated estimate was produced"]  # e.g. the step budget ran out

    reasons: list[str] = []
    if state["confidence"] < settings.HITL_CONFIDENCE_THRESHOLD:
        reasons.append(f"confidence {state['confidence']} is below the {settings.HITL_CONFIDENCE_THRESHOLD} threshold")
    if validation["grounded_ratio"] < settings.HITL_MIN_GROUNDED_RATIO:
        reasons.append(
            f"only {validation['grounded_ratio']:.0%} of the components have a historical precedent "
            f"(minimum {settings.HITL_MIN_GROUNDED_RATIO:.0%}): {', '.join(validation['unbudgeted'])}"
        )
    if validation["wide_range"]:
        reasons.append(f"historical references disagree too much for: {', '.join(validation['wide_range'])}")
    if state.get("errors"):
        reasons.append(f"{len(state['errors'])} processing errors: {state['errors']}")
    return reasons


def human_review_gate(state: SupervisorState) -> dict:
    # The validator wrote facts; this gate owns the verdict (so the threshold is just configuration)
    reasons = review_reasons(state)
    if not reasons:
        logfire.info("human review not needed", confidence=state.get("confidence"))
        return {"review": {"triggered": False, "reasons": []}}

    # Pause. Nothing above writes to the state: on resume this whole node runs again from the top,
    # and this time interrupt() returns the human decision instead of pausing.
    logfire.info("human review requested", reasons=reasons, confidence=state.get("confidence"))
    decision = interrupt(
        {
            "reason": "low_confidence_estimate",
            "reasons": reasons,
            "confidence": state.get("confidence"),
            "estimate": state.get("estimate"),
        }
    )
    logfire.info("human review resumed", decision=decision)
    logger.info("human_review_resumed", action=decision.get("action"))
    return {"review": {"triggered": True, "reasons": reasons}, "human_decision": decision}


def _apply_overrides(estimate: dict, overrides: dict[str, float]) -> dict:
    """The reviewer's hours replace the calculated ones; the total is recomputed."""
    components = []
    for component in estimate["components"]:
        if component["name"] in overrides:
            component = {**component, "estimated_hours": overrides[component["name"]], "unbudgeted": False, "adjusted_by_human": True}
        components.append(component)
    ignored = sorted(set(overrides) - {component["name"] for component in estimate["components"]})
    total = round(sum(component["estimated_hours"] for component in components), 1)
    return {**estimate, "components": components, "total_hours": total, "ignored_overrides": ignored}


@logfire.instrument("finalize", extract_args=False)
def finalize(state: SupervisorState) -> dict:
    estimate = state.get("estimate")
    review = state.get("review") or {}
    decision = state.get("human_decision") or {}
    if not estimate:
        return {"status": "needs_review"}

    actions: list[AgentAction] = []
    if not review.get("triggered"):
        status = "validated"
    else:
        action = decision.get("action")
        if action == "approve":
            status = "validated"
        elif action == "adjust":
            estimate = _apply_overrides(estimate, decision.get("hours_overrides") or {})
            status = "validated"
        else:  # "reject", or anything unexpected: never validate by accident
            status = "rejected"
        actions.append(
            AgentAction(agent="human", action=f"review:{action}", outcome="ok", summary=decision.get("note") or "")
        )

    logger.info("finalize", status=status, total_hours=estimate["total_hours"])
    final_estimate = {**estimate, "status": status, "review_reasons": review.get("reasons", []), "human_decision": decision or None}
    return {"status": status, "estimate": final_estimate, "agent_actions": actions}
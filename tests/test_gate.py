"""Human in the loop: pause only when needed, resume with approve / adjust / reject."""

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from app.graph.gate import finalize, human_review_gate
from app.graph.state import SupervisorState
from app.graph.tools import calculate_estimate, validate_estimate


def gate_graph():
    builder = StateGraph(SupervisorState)
    builder.add_node("human_review_gate", human_review_gate)
    builder.add_node("finalize", finalize)
    builder.add_edge(START, "human_review_gate")
    builder.add_edge("human_review_gate", "finalize")
    builder.add_edge("finalize", END)
    return builder.compile(checkpointer=InMemorySaver())  # interrupt() needs a checkpointer


def validated_state(budget_matches, sap_references: list[float]) -> dict:
    estimate = calculate_estimate(
        [
            {"name": "Mobile app", "reference_amounts": [100.0], "source_ids": ["1"]},
            {"name": "SAP integration", "reference_amounts": sap_references, "source_ids": ["3"] if sap_references else []},
        ]
    )
    validation = validate_estimate(estimate, budget_matches)
    return {"estimate": estimate, "budget_matches": budget_matches, "errors": [], "validation": validation, "confidence": validation["confidence"]}


async def test_confident_estimate_is_validated_without_pausing(budget_matches):
    graph, config = gate_graph(), {"configurable": {"thread_id": "ok"}}
    result = await graph.ainvoke(validated_state(budget_matches, [80.0]), config)
    assert "__interrupt__" not in result
    assert result["status"] == "validated"
    assert result["review"] == {"triggered": False, "reasons": []}


@pytest.mark.parametrize(
    ("decision", "status", "total"),
    [
        ({"action": "approve"}, "validated", 115.0),
        ({"action": "adjust", "hours_overrides": {"SAP integration": 200.0}}, "validated", 315.0),
        ({"action": "reject"}, "rejected", 115.0),
    ],
)
async def test_unbudgeted_component_pauses_and_resumes(budget_matches, decision, status, total):
    graph, config = gate_graph(), {"configurable": {"thread_id": decision["action"]}}

    paused = await graph.ainvoke(validated_state(budget_matches, []), config)
    pending = paused["__interrupt__"][0].value
    assert pending["confidence"] == 0.5
    assert (await graph.aget_state(config)).next == ("human_review_gate",)

    result = await graph.ainvoke(Command(resume=decision), config)  # same thread_id: continue from the pause
    assert result["status"] == status
    assert result["estimate"]["total_hours"] == total
    assert result["agent_actions"][-1]["action"] == f"review:{decision['action']}"
    assert (await graph.aget_state(config)).next == ()

"""Wire the supervisor graph: a star. Only the supervisor routes; every specialist returns to it."""

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from app.graph.nodes import GraphContext
from app.graph.supervisor.agents import (
    budget_searcher,
    coherence_validator,
    estimate_generator,
    requirements_extractor,
)
from app.graph.supervisor.gate import finalize, human_review_gate
from app.graph.supervisor.privilege import verify_tool_grants
from app.graph.supervisor.state import SupervisorState
from app.graph.supervisor.supervisor import supervisor

SPECIALISTS = {
    "requirements_extractor": requirements_extractor,
    "budget_searcher": budget_searcher,
    "estimate_generator": estimate_generator,
    "coherence_validator": coherence_validator,
}


def build_supervisor_graph(checkpointer: BaseCheckpointSaver | None = None):
    verify_tool_grants()  # fail at startup on a misconfigured grant, not in the middle of a run
    builder = StateGraph(SupervisorState, context_schema=GraphContext)

    # supervisor -> {specialists, human_review_gate}: NO add_edge here. Those edges are drawn at
    # runtime by Command(goto=...); LangGraph reads the possible targets from its return annotation.
    builder.add_node("supervisor", supervisor)
    for name, specialist in SPECIALISTS.items():
        builder.add_node(name, specialist)
        builder.add_edge(name, "supervisor")  # every specialist reports back to the centre
    builder.add_node("human_review_gate", human_review_gate)
    builder.add_node("finalize", finalize)

    builder.add_edge(START, "supervisor")
    builder.add_edge("human_review_gate", "finalize")
    builder.add_edge("finalize", END)

    # A checkpointer is required for interrupt(): the paused state has to live somewhere
    return builder.compile(checkpointer=checkpointer)
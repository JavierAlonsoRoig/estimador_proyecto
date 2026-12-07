"""Toy graph to see how LangGraph state, nodes, edges and reducers behave. No LLM, no DB."""

import operator
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph


class State(TypedDict):
    counter: int                                # no reducer: a node's value REPLACES the old one
    log: Annotated[list[str], operator.add]     # reducer: a node's list is APPENDED (old + new)


def step_a(state: State) -> dict:
    print(f"  step_a sees counter={state['counter']} log={state['log']}")
    return {"counter": state["counter"] + 1, "log": ["a ran"]}   # partial update: only what changes


def step_b(state: State) -> dict:
    print(f"  step_b sees counter={state['counter']} log={state['log']}")
    return {"counter": state["counter"] * 10, "log": ["b ran"]}


builder = StateGraph(State)
builder.add_node("step_a", step_a)
builder.add_node("step_b", step_b)
builder.add_edge(START, "step_a")
builder.add_edge("step_a", "step_b")
builder.add_edge("step_b", END)
graph = builder.compile()

print("1) invoke: run the whole graph, get the final state")
final = graph.invoke({"counter": 1, "log": ["start"]})
print(f"  final state: {final}\n")

print("2) stream(updates): what each node returned, one by one")
for update in graph.stream({"counter": 1, "log": ["start"]}, stream_mode="updates"):
    print(f"  {update}")

print("\n3) the graph as a Mermaid diagram (paste it into https://mermaid.live)")
print(graph.get_graph().draw_mermaid())
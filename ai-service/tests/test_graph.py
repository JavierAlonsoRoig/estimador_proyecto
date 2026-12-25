"""The whole star graph end to end, with a scripted LLM and a fake search: no network, no Postgres."""

from types import SimpleNamespace

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.graph import privilege
from app.graph.build import build_supervisor_graph
from app.graph.steps import ComponentDraft, ComponentPlan, ReferenceSelection, ReferenceSelections, RequirementList
from tests.fakes import fake_llm

SEARCH_RESULTS = {
    "driver mobile app": [{"id": "1", "estimated_hours": 100.0, "relevance": "strong"}],
    "SAP IDocs": [{"id": "3", "estimated_hours": 80.0, "relevance": "weak"}],
}


@pytest.fixture
def fake_search(monkeypatch):
    async def search(context, arguments):
        items = [
            {**item, "budget_id": f"B-{item['id']}", "component": "historical", "description": "...", "relevance_score": 0.0}
            for item in SEARCH_RESULTS[arguments["query"]]
        ]
        return {"query": arguments["query"], "items": items}

    monkeypatch.setitem(privilege.TOOL_REGISTRY, "search_budgets", search)


def context(sap_ids: list[str], router_fails: bool = False) -> SimpleNamespace:
    outputs = {
        "RequirementList": RequirementList(requirements=["drivers use an app", "orders sync with SAP"]),
        "ComponentPlan": ComponentPlan(
            components=[
                ComponentDraft(name="Mobile app", category="mobile", search_query="driver mobile app", requirements=["drivers use an app"]),
                ComponentDraft(name="SAP integration", category="integration", search_query="SAP IDocs", requirements=["- orders sync with SAP"]),
            ]
        ),
        "ReferenceSelections": ReferenceSelections(
            selections=[
                ReferenceSelection(component="Mobile app", source_ids=["1"], reason="same scope"),
                ReferenceSelection(component="SAP integration", source_ids=sap_ids, reason="..."),
            ]
        ),
    }
    return SimpleNamespace(llm=fake_llm(outputs, router_fails), model="fake", reasoning_effort="low")


def run_config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


async def test_star_graph_runs_every_specialist_once_then_pauses_for_review(fake_search):
    graph = build_supervisor_graph(InMemorySaver())
    config = run_config("pause")

    paused = await graph.ainvoke({"transcript": "meeting"}, config, context=context(sap_ids=[]))
    state = (await graph.aget_state(config)).values
    assert state["completed_agents"] == ["requirements_extractor", "budget_searcher", "estimate_generator", "coherence_validator"]
    assert [row["source"] for row in state["routing_history"]] == ["llm"] * 5
    assert state["components"][1]["requirements"] == ["orders sync with SAP"]  # "- " prefix stripped
    assert paused["__interrupt__"][0].value["reasons"] == ["confidence 0.5 is below the 0.6 threshold"]

    final = await graph.ainvoke(Command(resume={"action": "adjust", "hours_overrides": {"SAP integration": 200.0}}), config, context=context([]))
    assert final["status"] == "validated"
    assert final["estimate"]["total_hours"] == 315.0


async def test_star_graph_survives_a_router_outage(fake_search):
    graph = build_supervisor_graph(InMemorySaver())
    config = run_config("fallback")
    result = await graph.ainvoke({"transcript": "meeting"}, config, context=context(sap_ids=["3"], router_fails=True))
    assert result["status"] == "validated"
    assert {row["source"] for row in result["routing_history"]} == {"fallback"}
    assert result["estimate"]["total_hours"] == 207.0  # (100 + 80) * 1.15

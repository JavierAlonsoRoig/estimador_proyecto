"""Synthetic state shared by the tests: two components, one with references, one without."""

import pytest


def match(component: str, chunk_id: str, hours: float, relevance: str = "strong") -> dict:
    return {
        "component": component,
        "chunk_id": chunk_id,
        "budget_id": f"B-{chunk_id}",
        "reference_component": f"historical {component}",
        "description": "...",
        "estimated_hours": hours,
        "relevance": relevance,
        "relevance_score": 1.5 if relevance == "strong" else -2.0,
    }


@pytest.fixture
def components() -> list[dict]:
    return [
        {"name": "Mobile app", "category": "mobile", "search_query": "driver mobile app", "requirements": ["r1"]},
        {"name": "SAP integration", "category": "integration", "search_query": "SAP IDocs", "requirements": ["r2"]},
    ]


@pytest.fixture
def budget_matches() -> list[dict]:
    return [
        match("Mobile app", "1", 100.0),
        match("Mobile app", "2", 120.0, relevance="partial"),
        match("SAP integration", "3", 80.0, relevance="weak"),
    ]

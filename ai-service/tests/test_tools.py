"""Deterministic tools: the numbers never come from the LLM, so they can be tested exactly."""

from app.graph.state import EstimationState
from app.graph.steps import ReferenceSelection, build_calculator_input
from app.graph.tools import calculate_estimate, validate_estimate


def test_calculate_estimate_uses_median_plus_contingency_and_flags_gaps():
    estimate = calculate_estimate(
        [
            {"name": "A", "reference_amounts": [100.0, 120.0, 400.0], "source_ids": ["1", "2", "3"]},
            {"name": "B", "reference_amounts": [], "source_ids": []},
        ]
    )
    a, b = estimate["components"]
    assert a["reference_median_hours"] == 120.0
    assert a["estimated_hours"] == 138.0  # 120 * 1.15
    assert b == {**b, "estimated_hours": 0.0, "unbudgeted": True}
    assert estimate["total_hours"] == 138.0
    assert estimate["warnings"] == []


def test_calculate_estimate_warns_when_one_reference_backs_two_components():
    estimate = calculate_estimate(
        [
            {"name": "A", "reference_amounts": [100.0], "source_ids": ["7"]},
            {"name": "B", "reference_amounts": [100.0], "source_ids": ["7"]},
        ]
    )
    assert len(estimate["warnings"]) == 1
    assert "source 7" in estimate["warnings"][0]


def test_validate_estimate_scores_relevance_and_grounding(budget_matches):
    estimate = calculate_estimate(
        [
            {"name": "Mobile app", "reference_amounts": [100.0, 120.0], "source_ids": ["1", "2"]},
            {"name": "SAP integration", "reference_amounts": [], "source_ids": []},
        ]
    )
    validation = validate_estimate(estimate, budget_matches)
    assert validation["confidence"] == 0.5  # (1.0 strong + 0.0 unbudgeted) / 2
    assert validation["grounded_ratio"] == 0.5
    assert validation["unbudgeted"] == ["SAP integration"]
    assert validation["wide_range"] == []


def test_validate_estimate_flags_a_wide_reference_range():
    matches = [
        {"component": "A", "chunk_id": "1", "estimated_hours": 50.0, "relevance": "partial"},
        {"component": "A", "chunk_id": "2", "estimated_hours": 400.0, "relevance": "partial"},
    ]
    estimate = calculate_estimate([{"name": "A", "reference_amounts": [50.0, 400.0], "source_ids": ["1", "2"]}])
    validation = validate_estimate(estimate, matches)
    assert validation["confidence"] == 0.6
    assert validation["wide_range"] == ["A"]


def test_build_calculator_input_takes_hours_from_matches_not_from_the_llm(components, budget_matches):
    state = EstimationState(components=components, budget_matches=budget_matches)
    selections = [
        # "id=1" is the echo the LLM sometimes produces; "3" belongs to another component
        ReferenceSelection(component="Mobile app", source_ids=["id=1", "3"], reason="..."),
    ]
    calculator_input, errors = build_calculator_input(state, selections)
    assert calculator_input[0] == {"name": "Mobile app", "reference_amounts": [100.0], "source_ids": ["1"]}
    assert calculator_input[1] == {"name": "SAP integration", "reference_amounts": [], "source_ids": []}
    assert any("dropped" in error for error in errors)
    assert any("no selection for 'SAP integration'" in error for error in errors)

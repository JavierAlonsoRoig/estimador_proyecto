"""Least privilege: a denied call raises before the tool runs; unknown agents get nothing."""

import pytest

from app.graph import privilege
from app.graph.privilege import AGENT_TOOL_GRANTS, PrivilegeViolation, guarded_dispatch, verify_tool_grants


def test_every_grant_names_a_registered_tool():
    verify_tool_grants()


def test_misconfigured_grant_fails_at_startup(monkeypatch):
    monkeypatch.setitem(AGENT_TOOL_GRANTS, "budget_searcher", {"search_budget"})  # typo
    with pytest.raises(RuntimeError, match="unknown tools"):
        verify_tool_grants()


@pytest.mark.parametrize(
    ("agent", "tool"),
    [
        ("requirements_extractor", "search_budgets"),  # no tools at all
        ("estimate_generator", "validate_estimate"),  # someone else's tool
        ("supervisor", "calculate_estimate"),  # the router only routes
        ("intruder", "search_budgets"),  # unknown agent: fail closed
    ],
)
async def test_denied_call_never_reaches_the_tool(monkeypatch, agent, tool):
    calls = []

    async def spy(context, arguments):
        calls.append(arguments)
        return {}

    monkeypatch.setitem(privilege.TOOL_REGISTRY, tool, spy)
    with pytest.raises(PrivilegeViolation):
        await guarded_dispatch(agent, tool, {}, context=None)
    assert calls == []


async def test_granted_call_runs_the_tool():
    result = await guarded_dispatch(
        "estimate_generator",
        "calculate_estimate",
        {"components": [{"name": "A", "reference_amounts": [10.0], "source_ids": ["1"]}]},
        context=None,
    )
    assert result["total_hours"] == 11.5

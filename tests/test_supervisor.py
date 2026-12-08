"""The router proposes; the three brakes decide whether the proposal stands."""

from types import SimpleNamespace

from langgraph.runtime import Runtime

from app.graph.supervisor import supervisor
from tests.fakes import fake_llm


def runtime(router_fails: bool = False, proposal: str | None = None) -> Runtime:
    llm = fake_llm(router_fails=router_fails)
    if proposal:  # a router that always proposes the same agent, legal or not
        async def parse(*, text_format, **_):
            return SimpleNamespace(
                output_parsed=text_format(next_agent=proposal, reason="forced"),
                usage=SimpleNamespace(input_tokens=1, output_tokens=1),
            )
        llm.responses.parse = parse
    return Runtime(context=SimpleNamespace(llm=llm))


def routed(command) -> tuple[str, str]:
    return command.goto, command.update["routing_history"][0]["source"]


async def test_follows_the_router_when_the_choice_is_legal():
    state = {"transcript": "x", "completed_agents": ["requirements_extractor"], "supervisor_steps": 1}
    assert routed(await supervisor(state, runtime())) == ("budget_searcher", "llm")


async def test_finish_goes_to_the_human_gate():
    done = ["requirements_extractor", "budget_searcher", "estimate_generator", "coherence_validator"]
    state = {"transcript": "x", "completed_agents": done, "supervisor_steps": 4}
    assert routed(await supervisor(state, runtime())) == ("human_review_gate", "llm")


async def test_brake_1_step_budget():
    state = {"transcript": "x", "completed_agents": [], "supervisor_steps": 99}
    assert routed(await supervisor(state, runtime())) == ("human_review_gate", "limit")


async def test_brake_2_illegal_choice_is_overridden():
    # Skipping the search: estimate_generator needs budget_searcher first
    state = {"transcript": "x", "completed_agents": ["requirements_extractor"], "supervisor_steps": 1}
    assert routed(await supervisor(state, runtime(proposal="estimate_generator"))) == ("budget_searcher", "fallback")


async def test_brake_2_no_agent_runs_twice():
    state = {"transcript": "x", "completed_agents": ["requirements_extractor"], "supervisor_steps": 1}
    assert routed(await supervisor(state, runtime(proposal="requirements_extractor"))) == ("budget_searcher", "fallback")


async def test_brake_3_router_down_follows_the_ladder():
    state = {"transcript": "x", "completed_agents": [], "supervisor_steps": 0}
    assert routed(await supervisor(state, runtime(router_fails=True))) == ("requirements_extractor", "fallback")

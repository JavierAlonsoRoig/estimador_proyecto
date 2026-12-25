"""A scripted stand-in for AsyncOpenAI: answers responses.parse by output schema. No network."""

from types import SimpleNamespace

from app.graph.supervisor import AGENTS


class FakeResponses:
    def __init__(self, outputs: dict, router_fails: bool = False):
        self.outputs = outputs  # schema name -> parsed object
        self.router_fails = router_fails
        self.calls: list[str] = []

    async def parse(self, *, text_format, input, **_):
        name = text_format.__name__
        self.calls.append(name)
        if name == "SupervisorDecision":
            if self.router_fails:
                raise ConnectionError("router down")
            # A well-behaved router: the next specialist that hasn't acted
            done = input.splitlines()[-1].split(": ", 1)[1]
            next_agent = next((agent for agent in AGENTS if agent not in done), "finish")
            parsed = text_format(next_agent=next_agent, reason="next in line")
        else:
            parsed = self.outputs[name]
        return SimpleNamespace(output_parsed=parsed, usage=SimpleNamespace(input_tokens=1, output_tokens=1))


def fake_llm(outputs: dict | None = None, router_fails: bool = False) -> SimpleNamespace:
    return SimpleNamespace(responses=FakeResponses(outputs or {}, router_fails))

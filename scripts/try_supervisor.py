"""Call the supervisor by hand at each stage of a run, plus the brakes. No graph, no DB."""

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langgraph.runtime import Runtime  # noqa: E402
from openai import AsyncOpenAI  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.graph.supervisor.supervisor import supervisor  # noqa: E402


async def main() -> None:
    saved = json.loads(Path("traces/graph_simple_gpt-5-mini_medium.json").read_text(encoding="utf-8"))
    # The supervisor only uses runtime.context.llm, so a minimal stand-in context is enough
    runtime = Runtime(context=SimpleNamespace(llm=AsyncOpenAI(api_key=get_settings().OPENAI_API_KEY)))

    agents = ["requirements_extractor", "budget_searcher", "estimate_generator", "coherence_validator"]
    stages = [
        {"transcript": saved["transcript"]},
        {"requirements": saved["requirements"], "components": saved["components"]},
        {"budget_matches": saved["budget_matches"]},
        {"estimate": saved["estimate"]},
        {"validation": {"issues": []}, "confidence": 1.0},
    ]
    state: dict = {}
    for done, stage in enumerate(stages):
        state = {**state, **stage, "completed_agents": agents[:done], "supervisor_steps": done}
        command = await supervisor(state, runtime)
        row = command.update["routing_history"][0]
        print(f"after {agents[:done] or 'nothing'}\n  -> {command.goto}  [{row['source']}] {row['reason']}\n")

    print(">>> brake 1: step budget exhausted")
    command = await supervisor({**state, "supervisor_steps": 99}, runtime)
    print(f"  -> {command.goto}  [{command.update['routing_history'][0]['source']}]\n")

    print(">>> brake 3: router down (invalid API key)")
    broken = Runtime(context=SimpleNamespace(llm=AsyncOpenAI(api_key="sk-invalid")))
    command = await supervisor({"transcript": "x", "completed_agents": [], "supervisor_steps": 0}, broken)
    print(f"  -> {command.goto}  [{command.update['routing_history'][0]['source']}] {command.update['routing_history'][0]['reason']}")


if __name__ == "__main__":
    asyncio.run(main())
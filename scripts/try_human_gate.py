"""Exercise the human gate on its own: pause, resume and the three decisions. No LLM, no Postgres."""

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402
from langgraph.graph import END, START, StateGraph  # noqa: E402
from langgraph.types import Command  # noqa: E402

from app.agent.tools import validate_estimate  # noqa: E402
from app.graph.supervisor.gate import finalize, human_review_gate  # noqa: E402
from app.graph.supervisor.state import SupervisorState  # noqa: E402


def mini_graph():
    builder = StateGraph(SupervisorState)
    builder.add_node("human_review_gate", human_review_gate)
    builder.add_node("finalize", finalize)
    builder.add_edge(START, "human_review_gate")
    builder.add_edge("human_review_gate", "finalize")
    builder.add_edge("finalize", END)
    return builder.compile(checkpointer=InMemorySaver())  # interrupt() needs a checkpointer


async def run(transcript: str, action: str) -> None:
    saved = json.loads(Path(f"traces/graph_{transcript}_gpt-5-mini_medium.json").read_text(encoding="utf-8"))
    validation = validate_estimate(saved["estimate"], saved["budget_matches"])
    state = {**saved, "errors": [], "validation": validation, "confidence": validation["confidence"]}
    graph, config = mini_graph(), {"configurable": {"thread_id": f"{transcript}-{action}"}}

    print(f"\n>>> {transcript} (confidence {validation['confidence']}) -> human decision: {action}")
    result = await graph.ainvoke(state, config)
    if "__interrupt__" in result:
        print(f"  PAUSED. next={(await graph.aget_state(config)).next}")
        for reason in result["__interrupt__"][0].value["reasons"]:
            print(f"    - {reason}")
        decision = {"action": action, "note": "test reviewer"}
        if action == "adjust":
            decision["hours_overrides"] = {name: 200.0 for name in validation["unbudgeted"]}
        result = await graph.ainvoke(Command(resume=decision), config)  # same thread_id: continue from the pause
    else:
        print("  not paused")
    print(f"  status={result['status']} total={result['estimate']['total_hours']}h next={(await graph.aget_state(config)).next}")


async def main() -> None:
    await run("simple", "approve")  # confidence 1.0: should not pause at all
    await run("complex", "approve")
    await run("complex", "adjust")
    await run("complex", "reject")


if __name__ == "__main__":
    asyncio.run(main())
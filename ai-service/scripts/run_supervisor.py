"""Run the supervisor graph on a transcript. If it pauses for human review, ask for a decision and resume."""

import argparse
import asyncio
import json
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import logfire  # noqa: E402
from langgraph.types import Command  # noqa: E402
from openai import AsyncOpenAI  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.db import SessionLocal, engine  # noqa: E402
from app.embedding_pipeline.embedder import OpenAIEmbedder  # noqa: E402
from app.graph.checkpointer import open_checkpointer  # noqa: E402
from app.graph.build import build_supervisor_graph  # noqa: E402
from app.graph.context import GraphContext  # noqa: E402
from app.observability import configure_observability  # noqa: E402
from app.retrieval.reranker import get_reranker  # noqa: E402

TRANSCRIPTS_DIR = Path("data/transcripts")


def load_transcript(name_or_path: str) -> tuple[str, str]:
    path = Path(name_or_path)
    if not path.exists():
        path = TRANSCRIPTS_DIR / f"sample_transcript_{name_or_path}.txt"
    return path.stem.removeprefix("sample_transcript_"), path.read_text(encoding="utf-8")


async def run_until_pause(graph, graph_input, config: dict, context: GraphContext, started: float) -> None:
    async for update in graph.astream(graph_input, config, stream_mode="updates", context=context):
        for node, change in update.items():
            elapsed = f"[{time.perf_counter() - started:6.1f}s]"
            if node == "__interrupt__":
                print(f"{elapsed} PAUSED: waiting for human review")
            elif node == "supervisor":
                row = change["routing_history"][0]
                print(f"{elapsed} supervisor -> {row['next_agent']}  [{row['source']}]")
            else:
                print(f"{elapsed} {node} -> updated {list(change or {})}")


def ask_decision(pending: dict, args: argparse.Namespace) -> dict:
    print("\n=== HUMAN REVIEW REQUESTED ===")
    print(f"  confidence: {pending['confidence']}")
    for reason in pending["reasons"]:
        print(f"  - {reason}")
    print(f"  estimate: {pending['estimate']['total_hours']}h")
    for component in pending["estimate"]["components"]:
        print(f"    {component['name']}: {component['estimated_hours']}h{'  UNBUDGETED' if component['unbudgeted'] else ''}")

    interactive = args.decision is None
    action = args.decision or input("\nDecision [approve / adjust / reject]: ").strip().lower()
    decision = {"action": action, "note": args.note if not interactive else input("Note for the record: ").strip()}
    if action == "adjust":
        overrides = {}
        for component in pending["estimate"]["components"]:
            if component["unbudgeted"]:
                prompt = f"  hours for '{component['name']}': "
                overrides[component["name"]] = float(input(prompt)) if interactive else args.adjust_hours
        decision["hours_overrides"] = overrides
    return decision


def print_report(state: dict) -> None:
    print("\n=== ROUTING (supervisor decisions) ===")
    for row in state.get("routing_history", []):
        print(f"  {row['step']}. -> {row['next_agent']:<24} [{row['source']}] {row['reason']}")
    print("\n=== AUDIT TRAIL (agent actions) ===")
    for action in state.get("agent_actions", []):
        print(f"  [{action['outcome']:^6}] {action['agent']:<24} {action['action']:<26} {action['summary']}")
    review = state.get("review") or {}
    print(f"\n=== HUMAN REVIEW: {'triggered' if review.get('triggered') else 'not needed'} ===")
    for reason in review.get("reasons", []):
        print(f"  - {reason}")
    if state.get("human_decision"):
        print(f"  decision: {state['human_decision']}")
    if state.get("estimate"):
        print("\n=== ESTIMATE ===")
        for component in state["estimate"]["components"]:
            flag = "  (set by human)" if component.get("adjusted_by_human") else "  UNBUDGETED" if component["unbudgeted"] else ""
            print(f"  {component['name']}: {component['estimated_hours']}h{flag}")
        print(f"  TOTAL: {state['estimate']['total_hours']}h   confidence={state.get('confidence')}")
    print(f"\n=== STATUS: {state.get('status')} ===")


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transcript", help="'simple', 'complex', 'edge_case', 'happy_path' or a path")
    parser.add_argument("--model", default=None, help="model of the specialists; defaults to settings.AGENT_MODEL")
    parser.add_argument("--effort", default=None, choices=["minimal", "low", "medium", "high"])
    parser.add_argument("--decision", default=None, choices=["approve", "adjust", "reject"], help="skip the prompt")
    parser.add_argument("--note", default="", help="reviewer note when --decision is given")
    parser.add_argument("--adjust-hours", type=float, default=200.0, help="hours per unbudgeted component with --decision adjust")
    args = parser.parse_args()
    configure_observability()

    settings = get_settings()
    name, transcript = load_transcript(args.transcript)
    thread_id = f"s14-estimation-{uuid.uuid4().hex[:12]}"  # one run = one checkpointer thread
    config = {"configurable": {"thread_id": thread_id}}
    print(f"thread_id: {thread_id}")

    async with open_checkpointer() as checkpointer, SessionLocal() as session:
        graph = build_supervisor_graph(checkpointer)
        context = GraphContext(
            session=session,
            embedder=OpenAIEmbedder(),
            reranker=get_reranker(),
            llm=AsyncOpenAI(api_key=settings.OPENAI_API_KEY),
            model=args.model or settings.AGENT_MODEL,
            reasoning_effort=args.effort or settings.AGENT_REASONING_EFFORT,
        )
        started = time.perf_counter()
        # One root span for the whole run, pause and resume included: one trace to deliver
        with logfire.span("supervisor estimation {transcript}", transcript=name, thread_id=thread_id):
            await run_until_pause(graph, {"transcript": transcript}, config, context, started)
            snapshot = await graph.aget_state(config)
            if snapshot.next:  # something is still pending: the run is paused at the human gate
                pending = snapshot.tasks[0].interrupts[0].value
                decision = ask_decision(pending, args)
                # Same thread_id + Command(resume=...): continue from the checkpoint, not from scratch
                await run_until_pause(graph, Command(resume=decision), config, context, time.perf_counter())
        final_state = (await graph.aget_state(config)).values
    await engine.dispose()

    print_report(final_state)
    Path("traces").mkdir(exist_ok=True)
    out_path = Path("traces") / f"supervisor_{name}_{context.model}.json"
    out_path.write_text(json.dumps(final_state, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"\nFinal state saved to {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
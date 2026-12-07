"""Run the estimation graph on a transcript, printing each node as it finishes."""

import argparse
import asyncio
import json
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import logfire  # noqa: E402
from openai import AsyncOpenAI  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.db import SessionLocal, engine  # noqa: E402
from app.embedding_pipeline.embedder import OpenAIEmbedder  # noqa: E402
from app.graph.build import build_graph  # noqa: E402
from app.graph.checkpointer import open_checkpointer  # noqa: E402
from app.graph.nodes import GraphContext  # noqa: E402
from app.observability import configure_observability  # noqa: E402
from app.retrieval.reranker import get_reranker  # noqa: E402

TRANSCRIPTS_DIR = Path("app/Fixtures/transcripts")



def load_transcript(name_or_path: str) -> tuple[str, str]:
    path = Path(name_or_path)
    if not path.exists():
        path = TRANSCRIPTS_DIR / f"sample_transcript_{name_or_path}.txt"
    return path.stem.removeprefix("sample_transcript_"), path.read_text(encoding="utf-8")


def print_summary(state: dict) -> None:
    print(f"\n=== REQUIREMENTS ({len(state['requirements'])}) ===")
    for requirement in state["requirements"]:
        print(f"  - {requirement}")
    print(f"\n=== COMPONENTS ({len(state['components'])}) ===")
    for component in state["components"]:
        print(f"  [{component['category']}] {component['name']}  (query: {component['search_query']})")
    print("\n=== ESTIMATE ===")
    estimate = state["estimate"]
    for component, selection in zip(estimate["components"], estimate["selections"]):
        flag = "  UNBUDGETED" if component["unbudgeted"] else ""
        print(f"  {component['name']}: {component['estimated_hours']}h  ids={component['source_ids']}{flag}")
        print(f"      reason: {selection['reason']}")
    print(f"  TOTAL: {estimate['total_hours']}h")
    print(f"\n=== STATUS: {state['status']} ===")
    for reason in estimate.get("review_reasons", []):
        print(f"  - {reason}")


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transcript", help="'simple', 'complex' or a path to a transcript file")
    parser.add_argument("--model", default=None, help="defaults to settings.AGENT_MODEL")
    parser.add_argument("--effort", default=None, choices=["minimal", "low", "medium", "high"])
    parser.add_argument("--thread-id", default=None, help="estimation id; a new one is generated if omitted")
    args = parser.parse_args()

    configure_observability()

    settings = get_settings()
    name, transcript = load_transcript(args.transcript)

    thread_id = args.thread_id or f"estimation-{uuid.uuid4().hex[:12]}"
    # Every run is a "thread": the checkpointer stores the state after each node under this id
    config = {"configurable": {"thread_id": thread_id}}
    print(f"thread_id: {thread_id}")

    async with open_checkpointer() as checkpointer, SessionLocal() as session:
        graph = build_graph(checkpointer)
        context = GraphContext(
            session=session,
            embedder=OpenAIEmbedder(),
            reranker=get_reranker(),
            llm=AsyncOpenAI(api_key=settings.OPENAI_API_KEY),
            model=args.model or settings.AGENT_MODEL,
            reasoning_effort=args.effort or settings.AGENT_REASONING_EFFORT,
        )
        started = time.perf_counter()
        final_state: dict = {}
        # "updates": what each node returned (to print progress); "values": the full state after it
                # Root span: the 5 node spans (and their OpenAI calls) hang from it as one trace
        
        with logfire.span("estimation graph {transcript}", transcript=name, thread_id=thread_id, model=context.model):
            # "updates": what each node returned (to print progress); "values": the full state after it
            async for mode, chunk in graph.astream(
                {"transcript": transcript}, config, stream_mode=["updates", "values"], context=context
            ):
                if mode == "updates":
                    for node, update in chunk.items():
                        print(f"[{time.perf_counter() - started:6.1f}s] {node} -> updated {list(update or {})}")
                else:
                    final_state = chunk

        # Read back from Postgres what the checkpointer saved for this thread
        history = [snapshot async for snapshot in graph.aget_state_history(config)]
        print(f"\ncheckpoints saved for {thread_id}: {len(history)}")
        for snapshot in reversed(history):
            print(f"  step {snapshot.metadata.get('step')}: next={snapshot.next}")
    await engine.dispose()

    print_summary(final_state)

    out_dir = Path("traces")
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"graph_{name}_{context.model}_{context.reasoning_effort}.json"
    out_path.write_text(json.dumps(final_state, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nFinal state saved to {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
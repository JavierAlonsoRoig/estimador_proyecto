"""Run the estimation agent on a transcript and save its trace (text + JSON)."""

import argparse
import asyncio
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agent.loop import format_trace, run_agent  # noqa: E402
from app.agent.tools import ToolExecutor  # noqa: E402
from app.db import SessionLocal, engine  # noqa: E402
from app.embedding_pipeline.embedder import OpenAIEmbedder  # noqa: E402
from app.retrieval.reranker import get_reranker  # noqa: E402

TRANSCRIPTS_DIR = Path("app/Fixtures/transcripts")


def load_transcript(name_or_path: str) -> tuple[str, str]:
    path = Path(name_or_path)
    if not path.exists():
        path = TRANSCRIPTS_DIR / f"sample_transcript_{name_or_path}.txt"
    return path.stem.removeprefix("sample_transcript_"), path.read_text(encoding="utf-8")


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transcript", help="'simple', 'complex' or a path to a transcript file")
    parser.add_argument("--model", default=None, help="defaults to settings.AGENT_MODEL")
    parser.add_argument("--effort", default=None, choices=["minimal", "low", "medium", "high"])
    parser.add_argument("--max-iterations", type=int, default=None)
    parser.add_argument("--out-dir", default="traces")
    args = parser.parse_args()

    name, transcript = load_transcript(args.transcript)
    async with SessionLocal() as session:
        executor = ToolExecutor(session, OpenAIEmbedder(), get_reranker())
        run = await run_agent(
            transcript, executor, model=args.model, reasoning_effort=args.effort, max_iterations=args.max_iterations
        )
    await engine.dispose()

    trace = format_trace(run)
    print(trace)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(exist_ok=True)
    stem = f"{name}_{run.model}_{run.reasoning_effort}"
    (out_dir / f"{stem}.txt").write_text(trace, encoding="utf-8")
    (out_dir / f"{stem}.json").write_text(json.dumps(asdict(run), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nTrace saved to {out_dir / stem}.txt / .json")


if __name__ == "__main__":
    asyncio.run(main())
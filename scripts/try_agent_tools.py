"""Call the agent tools directly, without the LLM, to check them before building the loop."""

import asyncio
import json
import sys
from pathlib import Path

# Running "python scripts/try_agent_tools.py" puts scripts/ on sys.path, not the project root,
# so "import app..." would fail without this.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agent.tools import calculate_estimate, search_budgets  # noqa: E402
from app.db import SessionLocal, engine  # noqa: E402
from app.embedding_pipeline.embedder import OpenAIEmbedder  # noqa: E402
from app.retrieval.reranker import get_reranker  # noqa: E402

QUERIES = [
    "OAuth 2.0 authentication backend with JWT sessions, multi-tenant token isolation and per-client rate limiting",
    "SAP ERP integration syncing billing, customers and item master via IDocs, with a middleware layer and retries",
]


async def main() -> None:
    embedder, reranker = OpenAIEmbedder(), get_reranker()
    async with SessionLocal() as session:
        for query in QUERIES:
            result = await search_budgets(session, embedder, reranker, query, filters=None)
            print(f"\n>>> {query}")
            for item in result["items"]:
                print(
                    f"  [{item['relevance']:<7} {item['relevance_score']:6.2f}] id={item['id']:<3} "
                    f"{item['budget_id']} {item['estimated_hours']:>6}h  {item['component']}"
                )
    await engine.dispose()

    print("\n>>> calculate_estimate")
    print(json.dumps(calculate_estimate([
        {"name": "Auth backend", "reference_amounts": [120.0], "source_ids": ["3"]},
        {"name": "SAP integration", "reference_amounts": [], "source_ids": []},
    ]), indent=2))


if __name__ == "__main__":
    asyncio.run(main())

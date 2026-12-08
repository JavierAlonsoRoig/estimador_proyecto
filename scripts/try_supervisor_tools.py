"""Check validate_estimate and the privilege guard without any LLM call."""

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agent.tools import validate_estimate  # noqa: E402
from app.graph.supervisor.privilege import PrivilegeViolation, guarded_dispatch, verify_tool_grants  # noqa: E402


async def main() -> None:
    verify_tool_grants()
    print("grants OK\n")

    # Reuse the final states saved by the session 13 graph: they already hold estimate + budget_matches
    for name in ["simple", "complex"]:
        state = json.loads(Path(f"traces/graph_{name}_gpt-5-mini_medium.json").read_text(encoding="utf-8"))
        print(f">>> {name}")
        print(json.dumps(validate_estimate(state["estimate"], state["budget_matches"]), indent=2))

    print("\n>>> requirements_extractor tries to search (must be denied)")
    try:
        await guarded_dispatch("requirements_extractor", "search_budgets", {"query": "x"}, context=None)
    except PrivilegeViolation as exc:
        print(f"DENIED: {exc}")


if __name__ == "__main__":
    asyncio.run(main())
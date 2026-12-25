"""Play the business backend against the supervisor API: start, look up, resume, resume again (409).

Usage (with uvicorn running): python scripts/demo_api.py [edge_case|simple|complex|happy_path]
"""

import json
import sys
from pathlib import Path

import httpx
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402

BASE = "http://localhost:8000/supervisor/estimate"
TRANSCRIPT = Path(f"data/transcripts/sample_transcript_{sys.argv[1] if len(sys.argv) > 1 else 'edge_case'}.txt")
HEADERS = {"X-Service-Token": get_settings().AI_SERVICE_TOKEN}

with httpx.Client(timeout=600, headers=HEADERS) as client:  # a full run takes a minute or two
    print(">>> START")
    started = client.post(BASE, json={"transcript": TRANSCRIPT.read_text(encoding="utf-8")}).json()
    estimation_id = started["estimation_id"]
    print(f"  {estimation_id} status={started['status']}")
    for row in started["routing_history"]:
        print(f"    {row['step']}. -> {row['next_agent']} [{row['source']}]")
    if started["status"] != "awaiting_human_review":
        print(json.dumps(started["estimate"], indent=2)[:1500])
        sys.exit()

    for reason in started["pending_review"]["reasons"]:
        print(f"  - {reason}")

    print("\n>>> GET (the pause survives in the checkpoint)")
    print(f"  status={client.get(f'{BASE}/{estimation_id}').json()['status']}")

    print("\n>>> RESUME with 'adjust'")
    draft = started["pending_review"]["estimate"]
    decision = {
        "action": "adjust",
        "hours_overrides": {c["name"]: 300.0 for c in draft["components"] if c["unbudgeted"]},
        "note": "manual estimate for components without precedent",
    }
    resumed = client.post(f"{BASE}/{estimation_id}/resume", json=decision).json()
    print(f"  status={resumed['status']} total={resumed['estimate']['total_hours']}h")
    for component in resumed["estimate"]["components"]:
        print(f"    {component['name']}: {component['estimated_hours']}h{'  (human)' if component.get('adjusted_by_human') else ''}")

    print("\n>>> RESUME again (must be 409)")
    again = client.post(f"{BASE}/{estimation_id}/resume", json={"action": "approve"})
    print(f"  HTTP {again.status_code}: {again.json()['detail']}")
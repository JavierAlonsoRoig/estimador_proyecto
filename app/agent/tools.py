"""Tools the estimation agent can call: JSON schemas (Responses API format) + implementations."""

import statistics
from typing import Any

import structlog
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.embedding_pipeline.embedder import OpenAIEmbedder
from app.retrieval.reranker import CrossEncoderReranker
from app.retrieval.service import retrieve
from app.retrieval.types import RetrievedChunk

logger = structlog.get_logger(__name__)

SECTORS = ["finance", "ecommerce", "healthcare", "industrial"]
MAX_SEARCH_RESULTS = 5
CONTINGENCY_FACTOR = 0.15

# Heuristic cut-offs on the ms-marco cross-encoder logit, from the session 10 runs
# (clearly relevant chunks scored > 0, unrelated ones around -10). Revisit with agent traces.
STRONG_MIN_SCORE = 0.0
PARTIAL_MIN_SCORE = -5.0

# Responses API format: flat {"type", "name", "description", "parameters", "strict"},
# NOT nested under a "function" key as in Chat Completions.
TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "name": "search_budgets",
        "description": (
            "Search the database of historical project budgets for components similar to ONE "
            "component of the new project. Call it once per component, with a focused English "
            "description of that component (what it does, key features, technologies). Do not "
            "pass the whole transcript or several components in one query. The historical "
            "budgets are written in English and cover finance, ecommerce, healthcare and "
            "industrial projects. Returns up to 5 historical budget components, best match "
            "first, each with its recorded estimated_hours and a relevance label: 'strong' "
            "(comparable scope), 'partial' (related, but the scope differs) or 'weak' (probably "
            "unrelated: do not use it as a reference). If no result is strong or partial, try "
            "once more with a rephrased or broader query before concluding that the component "
            "has no historical reference."
        ),
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "English description of a single component to find references for.",
                },
                "filters": {
                    "anyOf": [
                        {
                            "type": "object",
                            "properties": {
                                "sectors": {
                                    "anyOf": [
                                        {"type": "array", "items": {"type": "string", "enum": SECTORS}},
                                        {"type": "null"},
                                    ],
                                    "description": "Only return budgets from these client sectors; null for any sector.",
                                },
                                "min_year": {
                                    "anyOf": [{"type": "integer"}, {"type": "null"}],
                                    "description": "Only return budgets from this year onwards; null for any year.",
                                },
                            },
                            "required": ["sectors", "min_year"],
                            "additionalProperties": False,
                        },
                        {"type": "null"},
                    ],
                    "description": "Optional metadata filters. Use null unless you have a clear reason to narrow the search.",
                },
            },
            "required": ["query", "filters"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "calculate_estimate",
        "description": (
            "Compute the effort estimate in hours for a set of components from their historical "
            "reference amounts. Deterministic: for each component it takes the median of its "
            "reference_amounts and adds a 15% contingency; it never searches or invents numbers. "
            "Call it after you have searched references for every component, with one entry per "
            "component. Copy reference_amounts from the estimated_hours of the search results you "
            "chose (strong or partial only) and their ids into source_ids. A component with no "
            "usable reference must still be included, with empty reference_amounts and source_ids: "
            "it comes back with 0 hours and unbudgeted=true so the gap stays visible. If the result "
            "has warnings, fix the inputs and call it again before answering."
        ),
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "components": {
                    "type": "array",
                    "description": "One entry per component of the new project.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string", "description": "Component name, e.g. 'SAP ERP integration'."},
                            "reference_amounts": {
                                "type": "array",
                                "items": {"type": "number"},
                                "description": "estimated_hours of the historical items used as references.",
                            },
                            "source_ids": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "ids of those historical items, in the same order as reference_amounts.",
                            },
                        },
                        "required": ["name", "reference_amounts", "source_ids"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["components"],
            "additionalProperties": False,
        },
    },
]


def _parse_chunk_fields(content: str) -> dict[str, str]:
    # Chunk text is made of "Key: value" lines (the chunker joined them with a literal "\n")
    fields: dict[str, str] = {}
    for line in content.replace("\\n", "\n").splitlines():
        key, separator, value = line.strip().strip("[]").partition(": ")
        if separator:
            fields[key] = value
    return fields


def _relevance_label(score: float) -> str:
    if score >= STRONG_MIN_SCORE:
        return "strong"
    if score >= PARTIAL_MIN_SCORE:
        return "partial"
    return "weak"


def _to_search_item(chunk: RetrievedChunk) -> dict[str, Any]:
    fields = _parse_chunk_fields(chunk.content)
    metadata = chunk.metadata
    return {
        "id": str(chunk.chunk_id),
        "budget_id": metadata["budget_id"],
        "project": fields.get("Project", ""),
        "component": fields.get("Component", ""),
        "description": fields.get("Description", ""),
        "sector": metadata["client_sector"],
        "year": metadata["year"],
        "estimated_hours": metadata["estimated_hours"],
        "relevance": _relevance_label(chunk.score),
        "relevance_score": round(chunk.score, 2),
    }


async def search_budgets(
    session: AsyncSession,
    embedder: OpenAIEmbedder,
    reranker: CrossEncoderReranker,
    query: str,
    filters: dict[str, Any] | None,
) -> dict[str, Any]:
    """Wrap the session 10 retrieval (hybrid + rerank); filters narrow its output, never replace it."""
    settings = get_settings()
    # Rerank every candidate so the filters can still return up to MAX_SEARCH_RESULTS items
    result = await retrieve(
        session,
        embedder,
        query,
        mode="hybrid",
        top_k=settings.RECALL_K,
        recall_k=settings.RECALL_K,
        rrf_k=settings.RRF_K,
        reranker=reranker,
    )
    sectors = set((filters or {}).get("sectors") or [])
    min_year = (filters or {}).get("min_year")

    items: list[dict[str, Any]] = []
    for chunk in result.chunks:
        if sectors and chunk.metadata["client_sector"] not in sectors:
            continue
        if min_year is not None and chunk.metadata["year"] < min_year:
            continue
        items.append(_to_search_item(chunk))
        if len(items) == MAX_SEARCH_RESULTS:
            break

    logger.info("tool_search_budgets", query=query, filters=filters, results=len(items))
    return {"query": query, "items": items}


def calculate_estimate(components: list[dict[str, Any]]) -> dict[str, Any]:
    """Cost each component from its reference amounts (median + contingency), then total. No LLM."""
    breakdown: list[dict[str, Any]] = []
    for component in components:
        references = component["reference_amounts"]
        if references:
            # Median, not mean: one oversized historical budget shouldn't drag the estimate
            central = statistics.median(references)
            hours = round(central * (1 + CONTINGENCY_FACTOR), 1)
        else:
            # Never invent a number: cost it at 0 and flag it so the gap stays visible
            central, hours = 0.0, 0.0
        breakdown.append(
            {
                "name": component["name"],
                "reference_count": len(references),
                "reference_median_hours": central,
                "estimated_hours": hours,
                "source_ids": component["source_ids"],
                "unbudgeted": not references,
            }
        )

    total = round(sum(item["estimated_hours"] for item in breakdown), 1)
    unbudgeted = [item["name"] for item in breakdown if item["unbudgeted"]]

    # The same historical item behind several components = the same work counted twice
    used_by: dict[str, list[str]] = {}
    for item in breakdown:
        for source_id in item["source_ids"]:
            used_by.setdefault(source_id, []).append(item["name"])
    warnings = [
        f"source {source_id} is used by {len(names)} components ({'; '.join(names)}): the same "
        "historical work is counted more than once. Merge these components into one, or use a "
        "different reference for each."
        for source_id, names in used_by.items()
        if len(names) > 1
    ]

    summary = f"total={total}h across {len(breakdown)} components"
    if unbudgeted:
        summary += f"; unbudgeted: {', '.join(unbudgeted)}"
    logger.info(
        "tool_calculate_estimate",
        components=len(breakdown),
        total_hours=total,
        unbudgeted=unbudgeted,
        warnings=len(warnings),
    )
    return {
        "components": breakdown,
        "contingency_factor": CONTINGENCY_FACTOR,
        "total_hours": total,
        "summary": summary,
        "warnings": warnings,
    }

def validate_estimate(estimate: dict[str, Any], budget_matches: list[dict[str, Any]]) -> dict[str, Any]:
    """Deterministic checks on an estimate. Writes facts (confidence, issues), never a verdict."""
    settings = get_settings()
    by_key = {(match["component"], match["chunk_id"]): match for match in budget_matches}

    scores: list[float] = []
    issues: list[str] = list(estimate.get("warnings", []))  # e.g. the same reference used twice
    unbudgeted: list[str] = []
    wide_range: list[str] = []
    for component in estimate["components"]:
        if component["unbudgeted"]:
            scores.append(0.0)
            unbudgeted.append(component["name"])
            issues.append(f"'{component['name']}' has no historical reference")
            continue
        references = [by_key[(component["name"], source_id)] for source_id in component["source_ids"]]
        # A close match is worth more than a related-but-different one
        scores.append(1.0 if any(ref["relevance"] == "strong" for ref in references) else 0.6)
        hours = [ref["estimated_hours"] for ref in references]
        if len(hours) > 1 and max(hours) > settings.HITL_MAX_REFERENCE_SPREAD * min(hours):
            wide_range.append(component["name"])
            issues.append(
                f"'{component['name']}' references range from {min(hours)}h to {max(hours)}h: "
                "the historical range is too wide to trust the median"
            )

    total_components = len(estimate["components"])
    grounded_ratio = round((total_components - len(unbudgeted)) / total_components, 2) if total_components else 0.0
    mean_score = sum(scores) / len(scores) if scores else 0.0
    confidence = round(max(0.0, min(1.0, mean_score - 0.1 * len(estimate.get("warnings", [])))), 2)

    logger.info("tool_validate_estimate", confidence=confidence, grounded_ratio=grounded_ratio, issues=len(issues))
    return {
        "confidence": confidence,
        "grounded_ratio": grounded_ratio,
        "unbudgeted": unbudgeted,
        "wide_range": wide_range,
        "issues": issues,
    }

class ToolExecutor:
    """Dispatch a model's tool call to its implementation. Errors go back to the model as data."""

    def __init__(self, session: AsyncSession, embedder: OpenAIEmbedder, reranker: CrossEncoderReranker):
        self.session = session
        self.embedder = embedder
        self.reranker = reranker

    async def execute(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        try:
            if name == "search_budgets":
                return await search_budgets(
                    self.session, self.embedder, self.reranker, arguments["query"], arguments["filters"]
                )
            if name == "calculate_estimate":
                return calculate_estimate(arguments["components"])
            return {"error": f"unknown tool: {name}"}
        except Exception as exc:  # noqa: BLE001 - the model gets the error and can retry or move on
            logger.exception("tool_failed", tool=name)
            return {"error": f"{type(exc).__name__}: {exc}"}
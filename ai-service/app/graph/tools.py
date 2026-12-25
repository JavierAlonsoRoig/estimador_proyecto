"""Business tools of the specialists. Plain functions: agents reach them only through privilege.guarded_dispatch."""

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

MAX_SEARCH_RESULTS = 5
CONTINGENCY_FACTOR = 0.15

# Heuristic cut-offs on the ms-marco cross-encoder logit, from the session 10 runs
# (clearly relevant chunks scored > 0, unrelated ones around -10). Revisit with agent traces.
STRONG_MIN_SCORE = 0.0
PARTIAL_MIN_SCORE = -5.0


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

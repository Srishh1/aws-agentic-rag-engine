"""
Audit retrieval tool — queries the 'audit_docs' ChromaDB collection.

Returns structured results that include control_id, domain, severity,
and framework metadata so audit agents can cite specific controls.
"""
import json
import logging
from typing import Annotated
from langchain_core.tools import tool
from app.tools.retrieval import embed_text, get_collection

logger = logging.getLogger(__name__)
AUDIT_COLLECTION = "audit_docs"


def _format_result(i: int, doc: str, meta: dict, dist: float) -> str:
    score      = round(1 - dist, 3)
    ctrl_id    = meta.get("control_id", "—")
    ctrl_name  = meta.get("control_name", "")
    domain     = meta.get("domain", "—")
    severity   = meta.get("severity", "—")
    framework  = meta.get("framework", "—")
    source     = meta.get("source", "—")
    doc_type   = meta.get("type", "—")

    header = (
        f"[Ref {i} | score:{score} | id:{ctrl_id} | domain:{domain} "
        f"| severity:{severity} | framework:{framework} | type:{doc_type} | src:{source}]"
    )
    if ctrl_name:
        header += f"\nControl: {ctrl_name}"

    return f"{header}\n{doc}"


@tool
def retrieve_audit_reference(
    query: Annotated[str, "Search query — use control keywords, domain names, or audit questions"],
    num_results: Annotated[int, "Number of controls/chunks to retrieve (default 6)"] = 6,
) -> str:
    """
    Search the audit reference knowledge base.
    Returns matching controls with their control_id, domain, severity, framework,
    audit questions, and criteria — grounded in your organizational control library.

    Good queries:
      - "AI inventory governance accountability"
      - "prompt injection security LLM OWASP"
      - "cost optimization model selection over-engineering"
      - "data privacy GDPR compliance"
    """
    try:
        collection = get_collection(AUDIT_COLLECTION)

        count = collection.count()
        if count == 0:
            return (
                "⚠️  Audit reference knowledge base is EMPTY.\n"
                "Run: python audit_ingest.py --reset\n"
                "This will pull your JSON/TXT files from S3 and index them."
            )

        logger.info(f"Audit KB has {count} docs — querying: '{query[:60]}'")
        query_vector = embed_text(query)

        results = collection.query(
            query_embeddings=[query_vector],
            n_results=min(num_results, count),
            include=["documents", "metadatas", "distances"],
        )

        formatted = []
        for i, (doc, meta, dist) in enumerate(zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ), 1):
            formatted.append(_format_result(i, doc, meta, dist))

        return "\n\n---\n\n".join(formatted)

    except Exception as e:
        logger.error(f"Audit retrieval failed: {e}", exc_info=True)
        return f"Retrieval error: {str(e)}"


def get_audit_collection_stats() -> dict:
    """Return stats about what's in the audit KB — used by /audit/status endpoint."""
    try:
        collection = get_collection(AUDIT_COLLECTION)
        count = collection.count()
        if count == 0:
            return {"status": "empty", "total_docs": 0, "domains": [], "frameworks": []}

        # Sample up to 500 to get domain/framework distribution
        sample = collection.get(limit=min(500, count), include=["metadatas"])
        domains   = list({m.get("domain", "unknown")   for m in sample["metadatas"]})
        frameworks = list({m.get("framework", "unknown") for m in sample["metadatas"]})
        return {
            "status": "ready",
            "total_docs": count,
            "domains": sorted(domains),
            "frameworks": sorted(frameworks),
        }
    except Exception as e:
        return {"status": "error", "error": str(e), "total_docs": 0}
"""
API routes — two independent pipelines on the same FastAPI app:

  POST /api/v1/ask              → Financial RAG (existing)
  POST /api/v1/audit/run        → AI Ecosystem Audit (new)
  GET  /api/v1/audit/status     → Check audit KB health
  GET  /api/v1/audit/report/{filename} → Download generated PDF
  GET  /api/v1/health           → Health check
"""
import os
import logging
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage

from app.agents.supervisor import get_graph
from app.agents.audit.orchestrator import get_audit_graph
from app.tools.audit_retrieval import get_audit_collection_stats
from app.config import get_settings

logger = logging.getLogger(__name__)
router = APIRouter()


# ══════════════════════════════════════════════════════════════════
# EXISTING: Financial RAG
# ══════════════════════════════════════════════════════════════════

class QueryRequest(BaseModel):
    question:   str = Field(..., min_length=3, description="Your question about the documents")
    session_id: str = Field(default="default")


class QueryResponse(BaseModel):
    answer:            str
    session_id:        str
    sources_retrieved: bool


@router.post("/ask", response_model=QueryResponse)
async def ask(req: QueryRequest):
    """
    RAG Q&A over your ingested financial documents.
    Pipeline: Supervisor → Retriever → ChromaDB (Titan embeddings) → Answer Agent
    """
    try:
        graph = get_graph()
        result = graph.invoke({
            "messages":       [HumanMessage(content=req.question)],
            "final_answer":   "",
            "retrieval_done": False,
        })
        return QueryResponse(
            answer=result.get("final_answer", "No answer generated."),
            session_id=req.session_id,
            sources_retrieved=result.get("retrieval_done", False),
        )
    except Exception as e:
        logger.error(f"RAG pipeline error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ══════════════════════════════════════════════════════════════════
# NEW: AI Ecosystem Audit
# ══════════════════════════════════════════════════════════════════

class AuditRequest(BaseModel):
    org_name: str = Field(
        ...,
        min_length=2,
        description="Organization or system name (used in the report header)",
        example="Acme Corp AI Platform",
    )
    description: str = Field(
        ...,
        min_length=100,
        description=(
            "Full description of the organization's AI ecosystem. Include: "
            "which models are used, what tasks they perform, how agents are orchestrated, "
            "what infrastructure it runs on, what governance processes exist, "
            "data types processed, team size, and business use case."
        ),
        example=(
            "We run a customer support automation system using GPT-4o for all queries. "
            "It uses a 5-agent LangChain pipeline with web search, CRM lookup, and email tools. "
            "Deployed on a single EC2 instance. No monitoring. No guardrails. "
            "Processes customer PII including emails and payment info. Team of 3 engineers. "
            "No formal AI governance policy. No model documentation."
        ),
    )


class AuditResponse(BaseModel):
    org_name:          str
    overall_score:     int
    overall_rating:    str
    executive_summary: str
    dimensions_scored: int
    pdf_filename:      str
    pdf_download_url:  str
    kb_stats:          dict
    error:             str


@router.post("/audit/run", response_model=AuditResponse)
async def run_audit(req: AuditRequest):
    """
    Run a full 6-dimension AI ecosystem audit.

    Takes a plain-text description of the organization's AI systems and returns:
    - Score and rating per dimension
    - Specific findings grounded in your control library (from S3)
    - Prioritized recommendations
    - A downloadable enterprise PDF report

    ⏱ Takes 2–5 minutes (6 agents each doing retrieval + reasoning).
    """
    try:
        graph = get_audit_graph()
        result = graph.invoke({
            "org_name":          req.org_name,
            "description":       req.description,
            "findings":          [],
            "executive_summary": "",
            "overall_score":     0,
            "overall_rating":    "",
            "pdf_path":          "",
            "error":             "",
            "kb_stats":          {},
        })

        if result.get("error"):
            raise HTTPException(status_code=422, detail=result["error"])

        pdf_path = result.get("pdf_path", "")
        pdf_filename = os.path.basename(pdf_path) if pdf_path else ""

        return AuditResponse(
            org_name=result["org_name"],
            overall_score=result["overall_score"],
            overall_rating=result["overall_rating"],
            executive_summary=result["executive_summary"],
            dimensions_scored=len(result.get("findings", [])),
            pdf_filename=pdf_filename,
            pdf_download_url=f"/api/v1/audit/report/{pdf_filename}" if pdf_filename else "",
            kb_stats=result.get("kb_stats", {}),
            error=result.get("error", ""),
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Audit pipeline error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/audit/status")
async def audit_status():
    """
    Check what's in the audit knowledge base.
    Shows total docs, domains covered, and frameworks indexed.
    Run this after audit_ingest.py to confirm everything loaded correctly.
    """
    stats = get_audit_collection_stats()
    return {
        "audit_kb": stats,
        "message": (
            "Ready for audits." if stats["status"] == "ready"
            else "Run `python audit_ingest.py --reset` to populate the audit KB."
        )
    }


@router.get("/audit/report/{filename}")
async def download_report(filename: str):
    """Download a generated audit PDF report by filename."""
    cfg = get_settings()

    # Security: no path traversal
    if "/" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")

    path = os.path.join(cfg.reports_output_dir, filename)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail=f"Report not found: {filename}")

    return FileResponse(
        path=path,
        media_type="application/pdf",
        filename=filename,
    )


# ══════════════════════════════════════════════════════════════════
# Health
# ══════════════════════════════════════════════════════════════════

@router.get("/health")
async def health():
    return {"status": "ok", "service": "agentic-rag-audit", "endpoints": [
        "POST /api/v1/ask",
        "POST /api/v1/audit/run",
        "GET  /api/v1/audit/status",
        "GET  /api/v1/audit/report/{filename}",
    ]}
"""
Audit Orchestrator — LangGraph graph that runs the full audit pipeline.

Graph:
  START
    ↓
  validate_kb      — check audit_docs collection has content
    ↓
  run_dimensions   — run all 6 specialist agents sequentially
    ↓
  compile_report   — build executive summary + overall score
    ↓
  generate_pdf     — call pdf_report.py → write PDF to disk
    ↓
  END

State carries: org_name, description, findings[], pdf_path, error
"""
import logging
import os
from datetime import datetime
from typing import TypedDict

from langgraph.graph import StateGraph, END

from app.agents.audit.dimension_agents import run_all_audit_agents
from app.tools.audit_retrieval import get_audit_collection_stats
from app.tools.pdf_report import generate_audit_pdf
from app.config import get_settings

logger = logging.getLogger(__name__)


# ── State ─────────────────────────────────────────────────────────────────────

class AuditState(TypedDict):
    org_name:            str
    description:         str       # the AI ecosystem description submitted for audit
    findings:            list      # list of dimension finding dicts
    executive_summary:   str
    overall_score:       int
    overall_rating:      str
    pdf_path:            str
    error:               str
    kb_stats:            dict


# ── Nodes ─────────────────────────────────────────────────────────────────────

def validate_kb(state: AuditState) -> AuditState:
    """Check the audit KB is populated before running agents."""
    logger.info("Step 1/4: Validating audit knowledge base...")
    stats = get_audit_collection_stats()
    logger.info(f"  KB status: {stats['status']} | docs: {stats['total_docs']}")

    if stats["status"] == "empty":
        return {
            **state,
            "error": (
                "Audit knowledge base is empty. "
                "Run: python audit_ingest.py --reset\n"
                "This pulls your JSON/TXT files from S3 and indexes them."
            ),
            "kb_stats": stats,
        }

    return {**state, "kb_stats": stats, "error": ""}


def run_dimensions(state: AuditState) -> AuditState:
    """Run all 6 specialist audit agents."""
    if state.get("error"):
        return state

    logger.info("Step 2/4: Running 6 specialist audit agents...")
    findings = run_all_audit_agents(state["description"])
    logger.info(f"  Completed {len(findings)} dimension audits")
    return {**state, "findings": findings}


def compile_report(state: AuditState) -> AuditState:
    """Compute overall score + executive summary."""
    if state.get("error"):
        return state

    logger.info("Step 3/4: Compiling executive summary...")
    findings = state["findings"]

    valid_scores = [f["score"] for f in findings if isinstance(f.get("score"), int)]
    overall = round(sum(valid_scores) / len(valid_scores)) if valid_scores else 0

    rating = (
        "Critical"  if overall < 30 else
        "High Risk" if overall < 50 else
        "Moderate"  if overall < 70 else
        "Good"      if overall < 85 else
        "Excellent"
    )

    # Count severity distribution
    all_findings = [fn for f in findings for fn in f.get("findings", [])]
    critical_count = sum(1 for fn in all_findings if fn.get("severity") == "Critical")
    high_count     = sum(1 for fn in all_findings if fn.get("severity") == "High")
    total_recs     = sum(len(f.get("recommendations", [])) for f in findings)

    # Identify weakest and strongest dimensions
    sorted_dims = sorted(findings, key=lambda f: f.get("score", 0))
    weakest  = sorted_dims[0]["dimension"]  if sorted_dims else "N/A"
    strongest = sorted_dims[-1]["dimension"] if sorted_dims else "N/A"

    immediate_recs = [
        rec for f in findings
        for rec in f.get("recommendations", [])
        if rec.get("priority") == "Immediate"
    ]

    summary = (
        f"This audit evaluated {state['org_name']}'s AI ecosystem across six critical dimensions, "
        f"achieving an overall maturity score of {overall}/100 — rated {rating}. "
        f"Analysis identified {critical_count} critical and {high_count} high-severity issues "
        f"across {len(findings)} domains, with {total_recs} total recommendations. "
        f"The highest risk area is {weakest}, requiring immediate remediation, "
        f"while {strongest} demonstrates relative strength. "
    )
    if immediate_recs:
        summary += (
            f"There are {len(immediate_recs)} immediate-priority actions that should be "
            f"addressed before any further AI system expansion."
        )

    return {
        **state,
        "overall_score":     overall,
        "overall_rating":    rating,
        "executive_summary": summary,
    }


def generate_pdf(state: AuditState) -> AuditState:
    """Write the PDF report to disk."""
    if state.get("error"):
        return state

    logger.info("Step 4/4: Generating PDF report...")
    cfg = get_settings()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in state["org_name"])
    filename  = f"ai_audit_{safe_name}_{timestamp}.pdf"
    pdf_path  = os.path.join(cfg.reports_output_dir, filename)

    generate_audit_pdf(
        findings=state["findings"],
        org_name=state["org_name"],
        output_path=pdf_path,
        executive_summary=state["executive_summary"],
    )

    logger.info(f"  PDF saved: {pdf_path}")
    return {**state, "pdf_path": pdf_path}


# ── Route ─────────────────────────────────────────────────────────────────────

def should_continue(state: AuditState) -> str:
    return "abort" if state.get("error") else "continue"


# ── Build graph ───────────────────────────────────────────────────────────────

def build_audit_graph():
    g = StateGraph(AuditState)

    g.add_node("validate_kb",    validate_kb)
    g.add_node("run_dimensions", run_dimensions)
    g.add_node("compile_report", compile_report)
    g.add_node("generate_pdf",   generate_pdf)

    g.set_entry_point("validate_kb")

    g.add_conditional_edges("validate_kb", should_continue, {
        "continue": "run_dimensions",
        "abort":    END,
    })
    g.add_edge("run_dimensions", "compile_report")
    g.add_edge("compile_report", "generate_pdf")
    g.add_edge("generate_pdf",   END)

    return g.compile()


_audit_graph = None

def get_audit_graph():
    global _audit_graph
    if _audit_graph is None:
        _audit_graph = build_audit_graph()
        logger.info("Audit LangGraph compiled")
    return _audit_graph
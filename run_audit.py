"""
run_audit.py — CLI to run a full AI ecosystem audit end-to-end.

No API server needed. Run this directly to test the full pipeline.

Usage:
    # Audit from a text file containing the AI ecosystem description
    python run_audit.py --org "Acme Corp" --file ./my_architecture.txt

    # Audit from inline text (good for quick tests)
    python run_audit.py --org "Test Corp" --text "We use GPT-4 for everything..."

    # Use a built-in sample description (for first-run testing)
    python run_audit.py --org "Demo Corp" --sample
"""
import argparse
import json
import logging
import sys
from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# ── Sample description for testing ───────────────────────────────────────────
# A realistic but deliberately flawed AI architecture to generate interesting findings

SAMPLE_DESCRIPTION = """
Organization: Demo Financial Services Corp
Industry: Financial Services / Retail Banking
Team size: 8 engineers, 1 data scientist

AI Systems in Use:
1. Customer Support Chatbot
   - Model: GPT-4o (used for ALL queries including simple FAQs)
   - Framework: LangChain with 6 agents (search, CRM lookup, email, escalation, logging, formatter)
   - Deployment: Single EC2 t2.medium instance, no autoscaling
   - Data: Processes customer PII including account numbers, transaction history, email addresses
   - No content filtering or output guardrails configured
   - API keys stored in plain text in environment variables on the server

2. Fraud Detection Assistant
   - Model: Claude Opus 3 (most expensive tier, used for batch processing 50,000 transactions/day)
   - No fine-tuning despite highly domain-specific classification task
   - Sends raw transaction data including customer names to third-party API (data leaves EU)
   - No human review step before flagging accounts
   - Model version pinned to a deprecated version, no update process

3. Internal Knowledge Base Q&A
   - Model: GPT-4o-mini (appropriate choice)
   - RAG with ChromaDB, Titan Embeddings
   - No access controls — all employees can query all documents including HR and legal
   - No audit trail of who queried what
   - Documents ingested without any PII scrubbing

4. Loan Underwriting Assistant (recently launched)
   - Model: Fine-tuned GPT-3.5 on historical loan data
   - High-risk AI use case (financial decisions affecting individuals)
   - No bias testing conducted on protected characteristics
   - No explainability mechanism — outputs a yes/no with no reasoning
   - No EU AI Act high-risk classification assessment performed

Governance:
- No formal AI governance policy exists
- No AI inventory or registry of systems
- No model cards or documentation for any system
- No incident response process for AI failures
- No regular bias or fairness audits
- Engineers make model selection decisions ad-hoc

Infrastructure:
- All systems on a single AWS account with no environment separation
- No monitoring or alerting on model outputs
- No fallback mechanisms if API is unavailable
- Logs stored for 7 days only
- No disaster recovery plan for AI systems

Budget: Approximately $8,000/month on OpenAI/Anthropic API costs
"""


def print_summary(result: dict):
    print("\n" + "="*70)
    print("  AI ECOSYSTEM AUDIT — RESULTS SUMMARY")
    print("="*70)
    print(f"  Organization  : {result['org_name']}")
    print(f"  Overall Score : {result['overall_score']}/100")
    print(f"  Overall Rating: {result['overall_rating']}")
    print(f"  PDF Report    : {result.get('pdf_path', 'N/A')}")
    print("="*70)

    print("\n  DIMENSION SCORES:")
    for f in result.get("findings", []):
        score  = f.get("score", 0)
        rating = f.get("rating", "?")
        dim    = f.get("dimension", "?")
        bar    = "█" * (score // 10) + "░" * (10 - score // 10)
        print(f"  {dim:<40} [{bar}] {score:>3}/100  {rating}")

    print(f"\n  EXECUTIVE SUMMARY:\n  {result.get('executive_summary', '')}")

    print("\n  TOP CRITICAL FINDINGS:")
    for f in result.get("findings", []):
        for fn in f.get("findings", []):
            if fn.get("severity") in ("Critical", "High"):
                print(f"  [{fn['severity']:8}] [{f['dimension']}] {fn['issue']}")

    print("\n  IMMEDIATE ACTIONS REQUIRED:")
    for f in result.get("findings", []):
        for rec in f.get("recommendations", []):
            if rec.get("priority") == "Immediate":
                print(f"  → [{f['dimension']}] {rec['action']}")

    print("\n" + "="*70)


def main():
    parser = argparse.ArgumentParser(description="Run AI Ecosystem Audit")
    parser.add_argument("--org",    required=True, help="Organization name for the report")
    parser.add_argument("--file",   help="Path to text file with AI ecosystem description")
    parser.add_argument("--text",   help="Inline description string")
    parser.add_argument("--sample", action="store_true", help="Use built-in sample description")
    parser.add_argument("--json-out", help="Also save full result JSON to this path")
    args = parser.parse_args()

    # Load description
    if args.sample:
        description = SAMPLE_DESCRIPTION
        logger.info("Using built-in sample description")
    elif args.file:
        from pathlib import Path
        description = Path(args.file).read_text(encoding="utf-8")
        logger.info(f"Loaded description from: {args.file}")
    elif args.text:
        description = args.text
    else:
        print("Error: provide --sample, --file PATH, or --text 'description'")
        sys.exit(1)

    if len(description.strip()) < 100:
        print("Error: description is too short (min 100 chars). Provide more detail.")
        sys.exit(1)

    # Run the audit graph
    logger.info(f"Starting audit for: {args.org}")
    from app.agents.audit.orchestrator import get_audit_graph

    graph = get_audit_graph()
    result = graph.invoke({
        "org_name":          args.org,
        "description":       description,
        "findings":          [],
        "executive_summary": "",
        "overall_score":     0,
        "overall_rating":    "",
        "pdf_path":          "",
        "error":             "",
        "kb_stats":          {},
    })

    if result.get("error"):
        print(f"\n❌ Audit failed: {result['error']}")
        sys.exit(1)

    print_summary(result)

    if args.json_out:
        import json
        # findings contain non-serializable objects sometimes — clean them
        safe = {k: v for k, v in result.items() if k != "messages"}
        with open(args.json_out, "w") as f:
            json.dump(safe, f, indent=2, default=str)
        print(f"\n  Full JSON saved to: {args.json_out}")

    print(f"\n✅ PDF report: {result.get('pdf_path', 'N/A')}")


if __name__ == "__main__":
    main()
    
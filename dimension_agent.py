"""
Six specialist audit agents — each evaluates one dimension of the
organization's AI ecosystem and returns a structured finding dict.

Each agent:
  1. Retrieves relevant reference material from audit_docs KB
  2. Reasons against the submitted architecture description
  3. Returns a dict with: score, rating, findings, risks, recommendations
"""
import json
import logging
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.prebuilt import create_react_agent

from app.config import get_settings
from app.tools.audit_retrieval import retrieve_audit_reference

logger = logging.getLogger(__name__)

# ── Shared LLM factory ────────────────────────────────────────────────────────

def _llm():
    cfg = get_settings()
    return ChatOpenAI(model=cfg.openai_model, api_key=cfg.openai_api_key, temperature=0.1)


# ── Output schema prompt (appended to every agent) ────────────────────────────

OUTPUT_SCHEMA = """
After your analysis, respond ONLY with a JSON object — no markdown fences, no prose outside it.

{
  "dimension": "<dimension name>",
  "score": <integer 0-100>,
  "rating": "<Critical | High Risk | Moderate | Good | Excellent>",
  "summary": "<2-3 sentence executive summary of findings>",
  "findings": [
    {"issue": "<specific issue found>", "severity": "<Critical|High|Medium|Low>", "detail": "<explanation>"},
    ...
  ],
  "risks": ["<risk 1>", "<risk 2>", ...],
  "recommendations": [
    {"priority": "<Immediate|Short-term|Long-term>", "action": "<what to do>", "rationale": "<why>"},
    ...
  ],
  "frameworks_referenced": ["<NIST AI RMF>", "<EU AI Act>", "<ISO 42001>", ...]
}
"""


# ── 1. Governance & Compliance ────────────────────────────────────────────────

GOVERNANCE_PROMPT = """You are a Senior AI Governance & Compliance Auditor with expertise in
NIST AI RMF, EU AI Act, ISO/IEC 42001, GDPR, and enterprise AI governance frameworks.

Evaluate the submitted AI ecosystem description across:
- Existence and maturity of AI governance policies and accountability structures
- Model cards, datasheets, and documentation practices
- Bias testing, fairness evaluation, and audit trails
- Regulatory compliance posture (EU AI Act risk classification, sector-specific regs)
- Incident response and model monitoring processes
- Human oversight mechanisms and override capabilities

Use retrieve_audit_reference to ground findings in established frameworks.
Be specific — identify exact gaps, not generic observations.
""" + OUTPUT_SCHEMA


# ── 2. Cost Efficiency & Over-Engineering ─────────────────────────────────────

COST_PROMPT = """You are an AI FinOps and Architecture Efficiency Consultant.

Evaluate the submitted AI ecosystem for:
- Over-provisioned models (GPT-4o where GPT-4o-mini suffices, Claude Opus for simple tasks)
- Redundant infrastructure (multiple overlapping vector DBs, duplicate embedding pipelines)
- Unnecessary agent complexity (5-agent chains for tasks one LLM call handles)
- Missing cost controls (no caching, no rate limiting, no token budgets)
- Idle resources and underutilized services
- Build-vs-buy decisions that don't match team size or use case scale
- Estimated cost waste and right-sizing recommendations with concrete alternatives

Use retrieve_audit_reference for benchmarks and cost optimization patterns.
Give specific model swap recommendations with estimated savings percentages.
""" + OUTPUT_SCHEMA


# ── 3. Security & Data Privacy ────────────────────────────────────────────────

SECURITY_PROMPT = """You are an AI Security Architect and Data Privacy Specialist.

Evaluate the submitted AI ecosystem for:
- Prompt injection vulnerabilities in agent pipelines
- Data leakage risks (PII in prompts, training data exposure, RAG poisoning)
- Model access controls and API key management practices
- Supply chain risks (third-party model dependencies, open-source model provenance)
- Data residency and sovereignty issues (which data crosses which borders via API calls)
- Absence of output filtering, content moderation, or guardrails
- Logging and audit trail completeness for security forensics
- OWASP LLM Top 10 exposure

Use retrieve_audit_reference for security standards and known attack vectors.
""" + OUTPUT_SCHEMA


# ── 4. Model Selection & Architecture Appropriateness ─────────────────────────

MODEL_PROMPT = """You are an AI Systems Architect specializing in model selection and LLM architecture design.

Evaluate the submitted AI ecosystem for:
- Model-task alignment (is the chosen model appropriate for the stated use case?)
- Latency vs capability tradeoffs (is a 70B model being used where a 7B fine-tune would work?)
- Context window utilization and chunking strategies
- Fine-tuning vs RAG vs prompt engineering decision appropriateness
- Multi-modal capability gaps or unnecessary complexity
- Model versioning and update management risks
- Vendor lock-in exposure and portability
- Benchmark performance vs real-world task requirements

Use retrieve_audit_reference to compare against architecture best practices.
""" + OUTPUT_SCHEMA


# ── 5. Agent Design & Orchestration Risks ─────────────────────────────────────

AGENT_PROMPT = """You are an Agentic AI Systems Expert specializing in multi-agent architecture review.

Evaluate the submitted AI ecosystem for:
- Agent autonomy vs oversight balance (are agents taking actions they shouldn't without human approval?)
- Tool call surface area and blast radius (what can agents actually do and what's the worst case?)
- Memory architecture risks (short vs long-term, cross-user contamination, stale context)
- Supervisor/orchestrator single points of failure
- Loop detection and infinite recursion safeguards
- Agent-to-agent trust boundaries and privilege escalation risks
- Observability — is every agent action logged and traceable?
- Graceful degradation when sub-agents fail

Use retrieve_audit_reference for agentic AI safety literature and orchestration patterns.
""" + OUTPUT_SCHEMA


# ── 6. Infrastructure & Scalability ──────────────────────────────────────────

INFRA_PROMPT = """You are a Cloud Infrastructure Architect specializing in AI system scalability and reliability.

Evaluate the submitted AI ecosystem for:
- Single points of failure in the serving layer
- Auto-scaling configuration and cold start latency for inference
- Vector database scalability limits and index freshness
- Latency budget allocation across the full request chain
- Disaster recovery and model fallback strategies
- Observability stack completeness (metrics, traces, logs for AI-specific signals)
- CI/CD for model deployments and rollback capabilities
- Data pipeline reliability for RAG ingestion

Use retrieve_audit_reference for infrastructure reliability patterns.
""" + OUTPUT_SCHEMA


# ── Agent runner ──────────────────────────────────────────────────────────────

DIMENSION_CONFIGS = [
    ("governance",   "Governance & Compliance",              GOVERNANCE_PROMPT),
    ("cost",         "Cost Efficiency & Over-Engineering",   COST_PROMPT),
    ("security",     "Security & Data Privacy",              SECURITY_PROMPT),
    ("model",        "Model Selection & Architecture",       MODEL_PROMPT),
    ("agent_design", "Agent Design & Orchestration",         AGENT_PROMPT),
    ("infra",        "Infrastructure & Scalability",         INFRA_PROMPT),
]


def run_dimension_agent(
    dimension_key: str,
    dimension_name: str,
    system_prompt: str,
    architecture_description: str,
) -> dict:
    """
    Run one specialist audit agent for a single dimension.
    Returns a structured findings dict.
    """
    logger.info(f"Running audit agent: {dimension_name}")

    agent = create_react_agent(
        model=_llm(),
        tools=[retrieve_audit_reference],
        state_modifier=system_prompt,
    )

    result = agent.invoke({
        "messages": [HumanMessage(content=(
            f"Audit the following AI ecosystem description for the '{dimension_name}' dimension.\n\n"
            f"=== AI ECOSYSTEM DESCRIPTION ===\n{architecture_description}\n"
            f"=== END DESCRIPTION ===\n\n"
            f"Search the audit reference knowledge base for relevant standards and benchmarks, "
            f"then provide your structured audit findings as JSON."
        ))]
    })

    # Extract the last AI message content
    raw = result["messages"][-1].content.strip()

    # Strip markdown fences if model added them anyway
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    raw = raw.strip()

    try:
        parsed = json.loads(raw)
        parsed["dimension"] = dimension_name
        return parsed
    except json.JSONDecodeError:
        logger.error(f"JSON parse failed for {dimension_name}: {raw[:200]}")
        return {
            "dimension": dimension_name,
            "score": 0,
            "rating": "Error",
            "summary": "Audit agent failed to produce structured output.",
            "findings": [],
            "risks": [],
            "recommendations": [],
            "frameworks_referenced": [],
            "_raw": raw,
        }


def run_all_audit_agents(architecture_description: str) -> list[dict]:
    """
    Run all 6 specialist audit agents sequentially.
    Returns list of dimension finding dicts.
    """
    results = []
    for key, name, prompt in DIMENSION_CONFIGS:
        finding = run_dimension_agent(key, name, prompt, architecture_description)
        results.append(finding)
        logger.info(f"  ✓ {name}: {finding.get('rating', '?')} (score: {finding.get('score', '?')})")
    return results
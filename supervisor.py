"""
Supervisor Agent — the brain of the multi-agent system.

Workflow:
  User query
      ↓
  Supervisor  ──► decides: needs retrieval? direct answer?
      ↓
  Retriever Agent (hits AWS Bedrock KB)
      ↓
  Tool Executor (runs the actual retrieve_from_knowledge_base tool)
      ↓
  Answer Agent (synthesizes final response)
      ↓
  END
"""
import logging
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode

from app.config import get_settings
from app.tools.retrieval import retrieve_from_knowledge_base
from app.agents.retriever_agent import retriever_node
from app.agents.answer_agent import answer_node

logger = logging.getLogger(__name__)

# ── State schema ──────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    messages: list[BaseMessage]
    final_answer: str
    retrieval_done: bool


# ── Supervisor node ───────────────────────────────────────────────────────────

SUPERVISOR_PROMPT = """You are a supervisor managing a RAG pipeline with two specialist agents:

1. `retriever` — searches the AWS Bedrock Knowledge Base for relevant documents
2. `answer` — synthesizes a final answer from retrieved context

Decision rules:
- If the question needs factual information from documents → route to `retriever` first
- If retrieval has already been done → route to `answer`
- If it's a simple greeting or meta question → route directly to `answer`

Respond with ONLY one word: either `retriever` or `answer`"""


def supervisor_node(state: AgentState) -> AgentState:
    cfg = get_settings()
    llm = ChatOpenAI(model=cfg.openai_model, api_key=cfg.openai_api_key, temperature=0)

    if state.get("retrieval_done"):
        return {**state, "next": "answer"}

    messages = [SystemMessage(content=SUPERVISOR_PROMPT)] + state["messages"]
    response = llm.invoke(messages)
    decision = response.content.strip().lower()

    if "retriever" in decision:
        return {**state, "next": "retriever"}
    return {**state, "next": "answer"}


def route_after_supervisor(state: AgentState) -> str:
    return state.get("next", "answer")


def route_after_retriever(state: AgentState) -> str:
    """After retriever runs: check if there are pending tool calls."""
    last = state["messages"][-1]
    if hasattr(last, "tool_calls") and last.tool_calls:
        return "tools"
    return "answer"


def mark_retrieval_done(state: AgentState) -> AgentState:
    """Called after tool execution — marks retrieval as complete."""
    return {**state, "retrieval_done": True}


# ── Build the graph ───────────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    tool_node = ToolNode(tools=[retrieve_from_knowledge_base])

    graph = StateGraph(AgentState)

    graph.add_node("supervisor", supervisor_node)
    graph.add_node("retriever", retriever_node)
    graph.add_node("tools", tool_node)
    graph.add_node("mark_done", mark_retrieval_done)
    graph.add_node("answer", answer_node)

    graph.set_entry_point("supervisor")

    graph.add_conditional_edges("supervisor", route_after_supervisor, {
        "retriever": "retriever",
        "answer": "answer",
    })

    graph.add_conditional_edges("retriever", route_after_retriever, {
        "tools": "tools",
        "answer": "answer",
    })

    graph.add_edge("tools", "mark_done")
    graph.add_edge("mark_done", "answer")
    graph.add_edge("answer", END)

    return graph.compile()


# Singleton — compiled once at startup
_compiled_graph = None

def get_graph():
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph()
        logger.info("LangGraph multi-agent graph compiled")
    return _compiled_graph

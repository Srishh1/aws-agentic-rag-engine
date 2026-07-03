"""
Retriever Agent
Specialized agent whose only job is to search the Bedrock Knowledge Base
and return well-formatted context. The supervisor delegates retrieval here.
"""
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage
from app.config import get_settings
from app.tools.retrieval import retrieve_from_knowledge_base

RETRIEVER_SYSTEM_PROMPT = """You are a document retrieval specialist.

Your ONLY job:
1. Receive a user query
2. Call `retrieve_from_knowledge_base` with the best search query
3. If results are thin, call it AGAIN with a rephrased query
4. Return the retrieved context clearly formatted

Do NOT answer the question yourself. Just retrieve and return context.
Always cite the source file for each result."""


def build_retriever_agent():
    cfg = get_settings()
    llm = ChatOpenAI(
        model=cfg.openai_model,
        api_key=cfg.openai_api_key,
        temperature=0,
    ).bind_tools([retrieve_from_knowledge_base])

    return llm, RETRIEVER_SYSTEM_PROMPT


def retriever_node(state: dict) -> dict:
    """LangGraph node: runs the retriever agent."""
    llm, system_prompt = build_retriever_agent()
    messages = [SystemMessage(content=system_prompt)] + state["messages"]
    response = llm.invoke(messages)
    return {"messages": state["messages"] + [response]}

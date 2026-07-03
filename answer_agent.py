"""
Answer Agent
Takes the retrieved context (from Retriever Agent) and generates
a clean, grounded final answer. Uses OpenAI GPT via LangChain.
"""
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage
from app.config import get_settings

ANSWER_SYSTEM_PROMPT = """You are a helpful assistant that answers questions strictly based on provided context.

Rules:
- Answer ONLY from the retrieved context in the conversation
- If context doesn't contain the answer, say so clearly
- Be concise and direct
- Always mention which document/source supports your answer
- Do NOT make up information"""


def build_answer_agent():
    cfg = get_settings()
    llm = ChatOpenAI(
        model=cfg.openai_model,
        api_key=cfg.openai_api_key,
        temperature=0.2,
    )
    return llm, ANSWER_SYSTEM_PROMPT


def answer_node(state: dict) -> dict:
    """LangGraph node: generates final answer from retrieved context."""
    llm, system_prompt = build_answer_agent()
    messages = [SystemMessage(content=system_prompt)] + state["messages"]
    response = llm.invoke(messages)
    return {"messages": state["messages"] + [response], "final_answer": response.content}

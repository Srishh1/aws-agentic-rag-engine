import logging
from fastapi import FastAPI
from app.api.routes import router
from app.config import get_settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")

app = FastAPI(
    title="Agentic RAG — AWS Bedrock + OpenAI",
    description="Multi-agent RAG pipeline: LangGraph supervisor → AWS Bedrock Knowledge Base → OpenAI GPT",
    version="1.0.0",
)

app.include_router(router, prefix="/api/v1")


@app.on_event("startup")
async def startup():
    cfg = get_settings()
    logging.getLogger(__name__).info(
        f"Starting up | KB: {cfg.bedrock_kb_id} | Model: {cfg.openai_model}"
    )

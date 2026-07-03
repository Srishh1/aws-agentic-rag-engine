"""
Retrieval tool — ChromaDB (local) + Amazon Titan Embeddings (AWS Bedrock).

Flow:
  query text
      ↓
  Titan Embeddings (AWS Bedrock API call) → 1536-dim vector
      ↓
  ChromaDB similarity search (local, free)
      ↓
  Top-k document chunks returned to agent
"""
import json
import logging
import boto3
from typing import Annotated
import chromadb
from langchain_core.tools import tool
from app.config import get_settings

logger = logging.getLogger(__name__)


# ── Titan Embeddings via AWS Bedrock ─────────────────────────────────────────

def embed_text(text: str) -> list[float]:
    """
    Call Amazon Titan Embeddings V2 on AWS Bedrock.
    This is the ONLY AWS call in the whole system — replaces OpenSearch.
    Cost: ~$0.00002 per 1K tokens (basically free).
    """
    cfg = get_settings()
    client = boto3.client(
        "bedrock-runtime",
        region_name=cfg.aws_region,
        aws_access_key_id=cfg.aws_access_key_id,
        aws_secret_access_key=cfg.aws_secret_access_key,
    )
    body = json.dumps({
        "inputText": text[:8000],   # Titan V2 max input
        "dimensions": 1024,
        "normalize": True,
    })
    response = client.invoke_model(
        modelId="amazon.titan-embed-text-v2:0",
        body=body,
        contentType="application/json",
        accept="application/json",
    )
    result = json.loads(response["body"].read())
    return result["embedding"]


# ── ChromaDB client (singleton) ───────────────────────────────────────────────

_chroma_client = None
_collection = None


def get_collection():
    global _chroma_client, _collection
    if _collection is None:
        cfg = get_settings()
        _chroma_client = chromadb.PersistentClient(path=cfg.chroma_persist_dir)
        _collection = _chroma_client.get_or_create_collection(
            name=cfg.chroma_collection,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(f"ChromaDB ready | collection: {cfg.chroma_collection} | docs: {_collection.count()}")
    return _collection


# ── LangChain tool ────────────────────────────────────────────────────────────

@tool
def retrieve_from_knowledge_base(
    query: Annotated[str, "The search query to find relevant documents"],
    num_results: Annotated[int, "Number of results to retrieve (default 5)"] = 5,
) -> str:
    """
    Search the local ChromaDB vector store for relevant document chunks.
    Embeddings are generated using Amazon Titan Embeddings V2 (AWS Bedrock).
    Always call this before answering questions about uploaded documents.
    """
    try:
        collection = get_collection()

        if collection.count() == 0:
            return (
                "The knowledge base is empty. "
                "Please run `python ingest.py --docs ./docs` to ingest documents first."
            )

        query_vector = embed_text(query)

        results = collection.query(
            query_embeddings=[query_vector],
            n_results=min(num_results, collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        chunks = []
        for i, (doc, meta, dist) in enumerate(zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ), 1):
            score = 1 - dist   # cosine distance → similarity score
            source = meta.get("source", "unknown")
            page = meta.get("page", "?")
            chunks.append(
                f"[Result {i} | similarity: {score:.3f} | source: {source} | page: {page}]\n{doc}"
            )

        return "\n\n---\n\n".join(chunks)

    except Exception as e:
        logger.error(f"Retrieval failed: {e}")
        return f"Retrieval error: {str(e)}"
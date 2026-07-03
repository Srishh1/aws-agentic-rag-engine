"""
Document ingestion script.

Usage:
    python ingest.py --docs ./my_pdfs/
    python ingest.py --docs ./my_pdfs/ --reset   # wipe and re-ingest

What it does:
    1. Reads all PDFs and TXT files from the given folder
    2. Splits them into chunks (500 tokens, 50 overlap)
    3. Embeds each chunk using Amazon Titan Embeddings V2 (AWS Bedrock)
    4. Stores chunks + vectors in local ChromaDB

Run this ONCE before starting the API. Re-run whenever you add new documents.
"""
import argparse
import logging
import json
import time
import uuid
from pathlib import Path

import boto3
import chromadb
from pypdf import PdfReader
from dotenv import load_dotenv

load_dotenv()
from app.config import get_settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────

CHUNK_SIZE = 500        # characters per chunk
CHUNK_OVERLAP = 50      # overlap between chunks
BATCH_SIZE = 10         # embed N chunks per Bedrock call batch
RATE_LIMIT_DELAY = 0.1  # seconds between Bedrock calls (avoid throttling)


# ── Helpers ───────────────────────────────────────────────────────────────────

def read_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def read_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def chunk_text(text: str, source: str) -> list[dict]:
    """Split text into overlapping chunks with metadata."""
    chunks = []
    start = 0
    chunk_index = 0
    while start < len(text):
        end = start + CHUNK_SIZE
        chunk = text[start:end].strip()
        if chunk:
            chunks.append({
                "text": chunk,
                "metadata": {
                    "source": source,
                    "chunk_index": chunk_index,
                    "page": "n/a",
                }
            })
            chunk_index += 1
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


def embed_text(text: str, bedrock_client) -> list[float]:
    body = json.dumps({
        "inputText": text[:8000],
        "dimensions": 1024,
        "normalize": True,
    })
    response = bedrock_client.invoke_model(
        modelId="amazon.titan-embed-text-v2:0",
        body=body,
        contentType="application/json",
        accept="application/json",
    )
    return json.loads(response["body"].read())["embedding"]


# ── Main ──────────────────────────────────────────────────────────────────────

def ingest(docs_dir: str, reset: bool = False):
    cfg = get_settings()
    docs_path = Path(docs_dir)

    if not docs_path.exists():
        raise FileNotFoundError(f"Docs folder not found: {docs_dir}")

    # AWS Bedrock client (embeddings only)
    bedrock = boto3.client(
        "bedrock-runtime",
        region_name=cfg.aws_region,
        aws_access_key_id=cfg.aws_access_key_id,
        aws_secret_access_key=cfg.aws_secret_access_key,
    )

    # ChromaDB
    chroma = chromadb.PersistentClient(path=cfg.chroma_persist_dir)
    if reset:
        logger.info("Resetting collection...")
        chroma.delete_collection(cfg.chroma_collection)
    collection = chroma.get_or_create_collection(
        name=cfg.chroma_collection,
        metadata={"hnsw:space": "cosine"},
    )

    # Find files
    files = list(docs_path.glob("*.pdf")) + list(docs_path.glob("*.txt"))
    if not files:
        logger.warning(f"No PDF or TXT files found in {docs_dir}")
        return

    logger.info(f"Found {len(files)} file(s) to ingest")

    total_chunks = 0
    for file in files:
        logger.info(f"Processing: {file.name}")

        # Read
        if file.suffix.lower() == ".pdf":
            text = read_pdf(file)
        else:
            text = read_txt(file)

        if not text.strip():
            logger.warning(f"  Skipping {file.name} — empty content")
            continue

        # Chunk
        chunks = chunk_text(text, source=file.name)
        logger.info(f"  → {len(chunks)} chunks")

        # Embed + store in batches
        ids, embeddings, documents, metadatas = [], [], [], []
        for i, chunk in enumerate(chunks):
            try:
                vector = embed_text(chunk["text"], bedrock)
                ids.append(str(uuid.uuid4()))
                embeddings.append(vector)
                documents.append(chunk["text"])
                metadatas.append(chunk["metadata"])

                if len(ids) >= BATCH_SIZE:
                    collection.add(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)
                    ids, embeddings, documents, metadatas = [], [], [], []
                    logger.info(f"  Stored batch up to chunk {i+1}/{len(chunks)}")

                time.sleep(RATE_LIMIT_DELAY)

            except Exception as e:
                logger.error(f"  Failed chunk {i}: {e}")
                continue

        # Store remaining
        if ids:
            collection.add(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)

        total_chunks += len(chunks)
        logger.info(f"  ✓ Done: {file.name}")

    logger.info(f"\n✅ Ingestion complete — {total_chunks} chunks across {len(files)} files")
    logger.info(f"   ChromaDB at: {cfg.chroma_persist_dir}")
    logger.info(f"   Total docs in collection: {collection.count()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest documents into ChromaDB using Titan Embeddings")
    parser.add_argument("--docs", required=True, help="Path to folder containing PDFs/TXTs")
    parser.add_argument("--reset", action="store_true", help="Wipe existing collection before ingesting")
    args = parser.parse_args()
    ingest(args.docs, reset=args.reset)
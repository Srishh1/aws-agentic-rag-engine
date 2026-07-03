"""
audit_ingest.py — Pull audit reference docs from S3 and index into ChromaDB.

Handles two file types from your S3 bucket:
  - JSON control files  (your enterprise control schema with control_id, keywords, etc.)
  - TXT summary files   (framework summaries like EU AI Act, NIST RMF)

Usage:
    # Pull everything from S3 and index it
    python audit_ingest.py

    # Wipe existing audit collection and re-index
    python audit_ingest.py --reset

    # Also load from a local folder (useful while building your dataset)
    python audit_ingest.py --local ./audit_docs

How it works:
    1. Lists all objects in your S3 bucket
    2. Downloads JSON control files → parses each control as its own searchable document
       (keywords, audit_questions, criteria all embedded together for rich retrieval)
    3. Downloads TXT files → chunks them normally
    4. Embeds everything via Amazon Titan Embeddings V2
    5. Stores in ChromaDB 'audit_docs' collection (separate from your RAG 'rag_docs')

Add new files to S3 any time → re-run this script to update the index.
"""

import argparse
import json
import logging
import time
import uuid
from io import BytesIO
from pathlib import Path

import boto3
import chromadb
from dotenv import load_dotenv

load_dotenv()
from app.config import get_settings
from app.tools.retrieval import embed_text, get_chroma_client

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)

AUDIT_COLLECTION = "audit_docs"
CHUNK_SIZE       = 800    # chars — slightly larger than RAG since controls are dense
CHUNK_OVERLAP    = 80
RATE_LIMIT_DELAY = 0.15   # seconds between Titan calls


# ── S3 helpers ────────────────────────────────────────────────────────────────

def get_s3_client():
    cfg = get_settings()
    return boto3.client(
        "s3",
        region_name=cfg.aws_region,
        aws_access_key_id=cfg.aws_access_key_id,
        aws_secret_access_key=cfg.aws_secret_access_key,
    )


def list_s3_objects(s3, bucket: str) -> list[dict]:
    """List all objects in bucket. Returns [{key, size}]"""
    objects = []
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.endswith("/"):   # skip folder markers
                continue
            if not (key.endswith(".json") or key.endswith(".txt")):
                continue
            objects.append({"key": key, "size": obj["Size"]})
    return objects


def download_s3_object(s3, bucket: str, key: str) -> bytes:
    resp = s3.get_object(Bucket=bucket, Key=key)
    return resp["Body"].read()


# ── JSON control file parser ──────────────────────────────────────────────────

def parse_control_file(raw: bytes, source_key: str) -> list[dict]:
    """
    Parse your JSON control schema into individual searchable documents.
    Each control becomes its own ChromaDB entry with rich text + metadata.

    Handles both:
      - Single control file: {"controls": [...]}
      - Any top-level structure that contains a "controls" array
    """
    try:
        data = json.loads(raw.decode("utf-8"))
    except json.JSONDecodeError as e:
        logger.error(f"  JSON parse error in {source_key}: {e}")
        return []

    # Find controls array wherever it lives
    controls = None
    if isinstance(data, list):
        controls = data
    elif isinstance(data, dict):
        controls = data.get("controls") or data.get("items") or data.get("data")
        if controls is None:
            # Maybe the file IS a single control
            if "control_id" in data:
                controls = [data]

    if not controls:
        logger.warning(f"  No 'controls' array found in {source_key} — treating as raw text")
        return [{"text": json.dumps(data, indent=2), "metadata": {
            "source": source_key, "type": "json_raw", "control_id": "n/a",
            "domain": "unknown", "severity": "unknown", "framework": data.get("framework", "unknown"),
        }}]

    framework = data.get("framework", "unknown") if isinstance(data, dict) else "unknown"
    docs = []

    for ctrl in controls:
        if not isinstance(ctrl, dict):
            continue

        control_id   = ctrl.get("control_id", str(uuid.uuid4())[:8])
        control_name = ctrl.get("control_name", "Unnamed Control")
        domain       = ctrl.get("domain", "General")
        severity     = ctrl.get("severity", "Medium")
        description  = ctrl.get("description", "")
        keywords     = ctrl.get("keywords", [])
        audit_qs     = ctrl.get("audit_questions", [])
        criteria     = ctrl.get("audit_criteria", [])
        evidence     = ctrl.get("evidence_required", [])
        mapped_fw    = ctrl.get("mapped_frameworks", [])

        # Build a rich text blob that makes this control highly searchable
        # We combine all fields so semantic search can match on any aspect
        text_parts = [
            f"Control: {control_id} — {control_name}",
            f"Framework: {framework}",
            f"Domain: {domain}",
            f"Severity: {severity}",
            f"Mapped to: {', '.join(mapped_fw) if mapped_fw else 'N/A'}",
            f"Keywords: {', '.join(keywords) if keywords else 'N/A'}",
            f"Description: {description}",
        ]

        if audit_qs:
            text_parts.append("Audit Questions:")
            text_parts.extend([f"  - {q}" for q in audit_qs])

        if criteria:
            text_parts.append("Audit Criteria:")
            text_parts.extend([f"  - {c}" for c in criteria])

        if evidence:
            text_parts.append("Evidence Required:")
            text_parts.extend([f"  - {e}" for e in evidence])

        full_text = "\n".join(text_parts)

        docs.append({
            "text": full_text,
            "metadata": {
                "source":       source_key,
                "type":         "control",
                "control_id":   control_id,
                "control_name": control_name,
                "domain":       domain,
                "severity":     severity,
                "framework":    framework,
                "mapped_frameworks": json.dumps(mapped_fw),
            }
        })

    logger.info(f"  Parsed {len(docs)} controls from {source_key}")
    return docs


# ── TXT file parser ───────────────────────────────────────────────────────────

def parse_txt_file(raw: bytes, source_key: str) -> list[dict]:
    """Chunk a text file into overlapping segments."""
    text = raw.decode("utf-8", errors="ignore").strip()
    if not text:
        return []

    # Infer framework name from filename
    name = Path(source_key).stem.replace("_", " ").title()

    chunks = []
    start  = 0
    idx    = 0
    while start < len(text):
        end   = start + CHUNK_SIZE
        chunk = text[start:end].strip()
        if chunk:
            chunks.append({
                "text": chunk,
                "metadata": {
                    "source":     source_key,
                    "type":       "txt_chunk",
                    "control_id": f"TXT-{idx:04d}",
                    "domain":     name,
                    "severity":   "n/a",
                    "framework":  name,
                    "chunk_idx":  str(idx),
                }
            })
            idx += 1
        start += CHUNK_SIZE - CHUNK_OVERLAP

    logger.info(f"  Split into {len(chunks)} chunks from {source_key}")
    return chunks


# ── Local folder loader (same logic, reads from disk) ─────────────────────────

def load_local_folder(folder: str) -> list[dict]:
    """Load JSON + TXT files from a local folder."""
    p = Path(folder)
    if not p.exists():
        raise FileNotFoundError(f"Local folder not found: {folder}")

    all_docs = []
    for f in sorted(p.rglob("*")):
        if f.suffix == ".json":
            raw = f.read_bytes()
            docs = parse_control_file(raw, str(f.relative_to(p)))
            all_docs.extend(docs)
        elif f.suffix == ".txt":
            raw = f.read_bytes()
            docs = parse_txt_file(raw, str(f.relative_to(p)))
            all_docs.extend(docs)

    return all_docs


# ── ChromaDB writer ───────────────────────────────────────────────────────────

def write_to_chroma(docs: list[dict], collection) -> int:
    """Embed and store docs in ChromaDB. Returns count stored."""
    stored = 0
    for i, doc in enumerate(docs):
        text = doc["text"]
        meta = doc["metadata"]

        # Ensure all metadata values are strings (ChromaDB requirement)
        clean_meta = {k: str(v) for k, v in meta.items()}

        try:
            vector = embed_text(text)
            collection.add(
                ids=[str(uuid.uuid4())],
                embeddings=[vector],
                documents=[text],
                metadatas=[clean_meta],
            )
            stored += 1

            if (i + 1) % 10 == 0:
                logger.info(f"    Stored {i+1}/{len(docs)} documents...")

            time.sleep(RATE_LIMIT_DELAY)

        except Exception as e:
            logger.error(f"    Failed to embed doc {i} ({meta.get('control_id','?')}): {e}")
            continue

    return stored


# ── Main ──────────────────────────────────────────────────────────────────────

def run(reset: bool = False, local_folder: str | None = None):
    cfg = get_settings()

    # Set up ChromaDB collection
    chroma = get_chroma_client()
    if reset:
        logger.info("Resetting audit_docs collection...")
        try:
            chroma.delete_collection(AUDIT_COLLECTION)
        except Exception:
            pass

    collection = chroma.get_or_create_collection(
        name=AUDIT_COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )
    logger.info(f"ChromaDB audit_docs | existing docs: {collection.count()}")

    all_docs = []

    # ── Pull from S3 ──────────────────────────────────────────────
    logger.info(f"\nConnecting to S3 bucket: {cfg.s3_audit_bucket}")
    s3 = get_s3_client()

    try:
        objects = list_s3_objects(s3, cfg.s3_audit_bucket)
        logger.info(f"Found {len(objects)} files in S3")

        for obj in objects:
            key  = obj["key"]
            size = obj["size"]
            logger.info(f"\nDownloading: {key} ({size} bytes)")

            raw = download_s3_object(s3, cfg.s3_audit_bucket, key)

            if key.endswith(".json"):
                docs = parse_control_file(raw, key)
            elif key.endswith(".txt"):
                docs = parse_txt_file(raw, key)
            else:
                continue

            all_docs.extend(docs)

    except Exception as e:
        logger.warning(f"S3 pull failed: {e}")
        logger.warning("Continuing with local files only (if --local provided)")

    # ── Load from local folder too (optional) ─────────────────────
    if local_folder:
        logger.info(f"\nLoading local files from: {local_folder}")
        local_docs = load_local_folder(local_folder)
        logger.info(f"  Loaded {len(local_docs)} documents from local folder")
        all_docs.extend(local_docs)

    if not all_docs:
        logger.error("No documents to ingest. Check S3 bucket name and credentials.")
        return

    # ── Embed and store ───────────────────────────────────────────
    logger.info(f"\nEmbedding and storing {len(all_docs)} documents via Titan Embeddings...")
    stored = write_to_chroma(all_docs, collection)

    logger.info(f"""
✅ Audit ingest complete
   Documents processed : {len(all_docs)}
   Successfully stored : {stored}
   Total in collection : {collection.count()}
   ChromaDB path       : {cfg.chroma_persist_dir}
""")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest audit reference docs from S3 into ChromaDB")
    parser.add_argument("--reset",  action="store_true", help="Wipe audit_docs collection before ingesting")
    parser.add_argument("--local",  type=str, default=None, help="Also load from a local folder")
    args = parser.parse_args()
    run(reset=args.reset, local_folder=args.local)
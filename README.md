# Agentic RAG — AWS Bedrock Titan Embeddings + ChromaDB + OpenAI + LangGraph

Multi-agent RAG pipeline. Embeddings via Amazon Titan (AWS Bedrock),
vector storage via ChromaDB (local, free), LLM via OpenAI GPT,
orchestrated with LangGraph supervisor pattern.

## Architecture

```
Your PDFs/TXTs
      ↓
 ingest.py
      ↓  (embed via Titan on Bedrock)
 ChromaDB  ←──── local folder, free, persists on disk
      ↑
      │  (query at runtime)
      │
User Query → FastAPI → LangGraph Supervisor (OpenAI)
                              ↓              ↓
                       Retriever Agent   Answer Agent
                              ↓
                      retrieve_from_knowledge_base()
                              ↓
                    Titan Embeddings (Bedrock) → ChromaDB search
                              ↓
                        context chunks → Answer Agent → response
```

## AWS Cost

| Service | What for | Cost |
|---|---|---|
| Titan Embeddings V2 | Embedding at ingest + query time | ~$0.00002/1K tokens |
| Nothing else | No OpenSearch, no KB, no extra IAM | $0 |

**Total for a portfolio project: under $0.10**

## Prerequisites

- AWS account with Bedrock access (Titan Embeddings V2 only)
- IAM user with `AmazonBedrockFullAccess`
- OpenAI API key

See `docs/AWS_SETUP.md` — only steps 1, 2 (Titan only), 5, 6 needed. Skip KB setup entirely.

## Quick Start

### 1. Configure
```bash
cp .env.example .env
# fill in AWS keys + OpenAI key
```

### 2. Add your documents
```bash
mkdir docs
# drop PDFs or TXT files into ./docs/
```

### 3. Ingest documents (run once)
```bash
pip install -r requirements.txt
python ingest.py --docs ./docs
```

You'll see logs like:
```
Processing: tesla_annual_report.pdf
  → 142 chunks
  Stored batch up to chunk 10/142
  ✓ Done
✅ Ingestion complete — 142 chunks
```

### 4. Run the API
```bash
# With Docker (recommended)
docker-compose up --build

# Or locally
uvicorn app.main:app --reload --port 8000
```

### 5. Ask questions
```bash
curl -X POST http://localhost:8000/api/v1/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What was Tesla revenue in 2023?"}'
```

Open http://localhost:8000/docs for interactive Swagger UI.

## Re-ingesting after adding new docs
```bash
python ingest.py --docs ./docs --reset
```

## Project Structure
```
agentic-rag/
├── app/
│   ├── main.py                  # FastAPI entrypoint
│   ├── config.py                # Settings from .env
│   ├── agents/
│   │   ├── supervisor.py        # LangGraph graph + routing
│   │   ├── retriever_agent.py   # Search-specialized agent
│   │   └── answer_agent.py      # Answer synthesis agent
│   ├── tools/
│   │   └── retrieval.py         # Titan Embeddings + ChromaDB search
│   └── api/
│       └── routes.py            # HTTP endpoints
├── ingest.py                    # One-time document ingestion script
├── docs/                        # Drop your PDFs here
├── chroma_db/                   # Auto-created by ingest.py
├── docs/AWS_SETUP.md
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```
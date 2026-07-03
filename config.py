from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    # AWS — Titan Embeddings + S3 for audit docs
    aws_access_key_id: str
    aws_secret_access_key: str
    aws_region: str = "us-east-1"

    # S3 bucket where your audit reference JSON/TXT files live
    s3_audit_bucket: str = "my-rag-knowledge-docs"

    # OpenAI
    openai_api_key: str
    openai_model: str = "gpt-4o-mini"

    # ChromaDB — local folder, created automatically
    chroma_persist_dir: str = "./chroma_db"
    chroma_collection: str  = "rag_docs"      # for financial RAG docs
    # audit_docs collection name is hardcoded in audit_ingest.py / audit_retrieval.py

    # PDF report output folder
    reports_output_dir: str = "./reports"

    # App
    app_port: int  = 8000
    log_level: str = "INFO"

    class Config:
        env_file = ".env"
        case_sensitive = False


@lru_cache
def get_settings() -> Settings:
    return Settings()
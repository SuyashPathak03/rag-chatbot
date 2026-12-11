"""Application configuration loaded from environment variables or .env."""

from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for FastAPI, OpenAI, ChromaDB, and MySQL."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # OpenAI
    openai_api_key: str = ""
    openai_chat_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"

    # Database (MySQL by default; falls back to local SQLite if left blank)
    database_url: str = "mysql+pymysql://rag_user:rag_password@localhost:3306/rag_chatbot"

    # ChromaDB
    chroma_persist_dir: str = "./data/chroma_db"
    chroma_collection: str = "rag_documents"

    # Chunking & Retrieval
    chunk_size: int = 800
    chunk_overlap: int = 150
    top_k: int = 4

    # API / CORS
    cors_origins: str = "*"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()

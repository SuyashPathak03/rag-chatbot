"""SQLAlchemy database engine and session management (MySQL with SQLite fallback)."""

from collections.abc import Generator
import os
from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from backend.config import get_settings


class Base(DeclarativeBase):
    """Declarative base for ORM models."""


def _resolve_database_url() -> str:
    if "DATABASE_URL" in os.environ:
        url = os.environ["DATABASE_URL"]
    else:
        url = get_settings().database_url
    if not url or not url.strip():
        os.makedirs("./data", exist_ok=True)
        return "sqlite:///./data/rag_chatbot.db"
    return url.strip()


def _create_engine(url: str):
    if url.startswith("sqlite"):
        return create_engine(
            url,
            connect_args={"check_same_thread": False},
            future=True,
        )
    return create_engine(
        url,
        pool_pre_ping=True,
        pool_recycle=3600,
        future=True,
    )


DATABASE_URL = _resolve_database_url()
engine = _create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)


def init_db() -> None:
    """Create all database tables if they do not exist."""
    from backend import models  # noqa: F401

    Base.metadata.create_all(bind=engine)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped SQLAlchemy session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

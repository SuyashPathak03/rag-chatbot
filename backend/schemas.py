"""Pydantic v2 request and response schemas for the FastAPI endpoints."""

from datetime import datetime
from pydantic import BaseModel, ConfigDict, Field


class DocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    filename: str
    content_type: str
    chunk_count: int
    file_size_bytes: int
    uploaded_at: datetime


class SourceChunk(BaseModel):
    doc_id: str
    filename: str
    chunk_index: int
    page: int | None = None
    score: float
    excerpt: str


class SessionCreateRequest(BaseModel):
    title: str = Field(default="New Chat", min_length=1, max_length=255)


class SessionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    title: str
    created_at: datetime
    updated_at: datetime


class MessageResponse(BaseModel):
    id: int
    session_id: str
    role: str
    content: str
    sources: list[SourceChunk] = Field(default_factory=list)
    created_at: datetime


class ChatRequest(BaseModel):
    session_id: str | None = None
    question: str = Field(..., min_length=1, max_length=4000)
    doc_ids: list[str] | None = None
    top_k: int = Field(default=4, ge=1, le=12)


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    sources: list[SourceChunk] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str
    database: str
    vector_store: str
    indexed_chunks: int

"""FastAPI application exposing document ingestion, session management, and RAG chat endpoints."""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import uuid

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import desc, text
from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.database import DATABASE_URL, get_db, init_db
from backend.models import ChatMessage, ChatSession, Document
from backend.rag_service import get_rag_service
from backend.schemas import (
    ChatRequest,
    ChatResponse,
    DocumentResponse,
    HealthResponse,
    MessageResponse,
    SessionCreateRequest,
    SessionResponse,
    SourceChunk,
)


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


settings = get_settings()
app = FastAPI(
    title="RAG Chatbot API",
    description="Document RAG chatbot powered by OpenAI, ChromaDB, FastAPI, and MySQL.",
    version="1.0.0",
    lifespan=lifespan,
)

origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins or ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check(db: Session = Depends(get_db)) -> HealthResponse:
    """Verify database connectivity and ChromaDB status."""
    db.execute(text("SELECT 1"))
    db_kind = "mysql" if DATABASE_URL.startswith("mysql") else "sqlite"
    try:
        chunks = get_rag_service().count_chunks()
        vector_status = "ready"
    except ValueError:
        chunks = 0
        vector_status = "missing_openai_api_key"
    return HealthResponse(
        status="ok",
        database=db_kind,
        vector_store=vector_status,
        indexed_chunks=chunks,
    )


# ---------------------------------------------------------------------------
# Document Management Endpoints
# ---------------------------------------------------------------------------


@app.post("/api/documents/upload", response_model=DocumentResponse, tags=["Documents"])
async def upload_document(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> DocumentResponse:
    """Upload a PDF, TXT, or Markdown document, index it in ChromaDB, and log metadata in MySQL."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required.")

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    doc_id = str(uuid.uuid4())
    try:
        rag = get_rag_service()
        chunk_count = rag.index_document(
            doc_id=doc_id,
            filename=file.filename,
            file_bytes=file_bytes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Indexing failed: {exc}") from exc

    doc_record = Document(
        id=doc_id,
        filename=file.filename,
        content_type=file.content_type or "application/octet-stream",
        chunk_count=chunk_count,
        file_size_bytes=len(file_bytes),
    )
    db.add(doc_record)
    db.commit()
    db.refresh(doc_record)
    return DocumentResponse.model_validate(doc_record)


@app.get("/api/documents", response_model=list[DocumentResponse], tags=["Documents"])
def list_documents(db: Session = Depends(get_db)) -> list[DocumentResponse]:
    """List all uploaded documents ordered by newest first."""
    docs = db.query(Document).order_by(desc(Document.uploaded_at)).all()
    return [DocumentResponse.model_validate(d) for d in docs]


@app.delete("/api/documents/{doc_id}", tags=["Documents"])
def delete_document(doc_id: str, db: Session = Depends(get_db)) -> dict[str, str]:
    """Delete a document's vectors from ChromaDB and its metadata row from MySQL."""
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")

    try:
        get_rag_service().delete_document(doc_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to remove vectors: {exc}") from exc

    db.delete(doc)
    db.commit()
    return {"status": "deleted", "doc_id": doc_id}


# ---------------------------------------------------------------------------
# Chat Session Endpoints
# ---------------------------------------------------------------------------


@app.post("/api/sessions", response_model=SessionResponse, tags=["Sessions"])
def create_session(
    payload: SessionCreateRequest,
    db: Session = Depends(get_db),
) -> SessionResponse:
    """Create a new chat session in MySQL."""
    session = ChatSession(title=payload.title)
    db.add(session)
    db.commit()
    db.refresh(session)
    return SessionResponse.model_validate(session)


@app.get("/api/sessions", response_model=list[SessionResponse], tags=["Sessions"])
def list_sessions(db: Session = Depends(get_db)) -> list[SessionResponse]:
    """List all chat sessions ordered by most recently updated."""
    sessions = db.query(ChatSession).order_by(desc(ChatSession.updated_at)).all()
    return [SessionResponse.model_validate(s) for s in sessions]


@app.get(
    "/api/sessions/{session_id}/messages",
    response_model=list[MessageResponse],
    tags=["Sessions"],
)
def get_session_messages(
    session_id: str,
    db: Session = Depends(get_db),
) -> list[MessageResponse]:
    """Retrieve full chat history for a session."""
    session = db.query(ChatSession).filter(ChatSession.id == session_id).first()
    if not session:
        raise HTTPException(status_code=404, detail="Chat session not found.")

    messages = (
        db.query(ChatMessage)
        .filter(ChatMessage.session_id == session_id)
        .order_by(ChatMessage.id.asc())
        .all()
    )

    output: list[MessageResponse] = []
    for msg in messages:
        parsed_sources = json.loads(msg.sources_json) if msg.sources_json else []
        output.append(
            MessageResponse(
                id=msg.id,
                session_id=msg.session_id,
                role=msg.role,
                content=msg.content,
                sources=[SourceChunk(**s) for s in parsed_sources],
                created_at=msg.created_at,
            )
        )
    return output


@app.delete("/api/sessions/{session_id}", tags=["Sessions"])
def delete_session(session_id: str, db: Session = Depends(get_db)) -> dict[str, str]:
    """Delete a chat session and all its messages."""
    session = db.query(ChatSession).filter(ChatSession.id == session_id).first()
    if not session:
        raise HTTPException(status_code=404, detail="Chat session not found.")
    db.delete(session)
    db.commit()
    return {"status": "deleted", "session_id": session_id}


# ---------------------------------------------------------------------------
# RAG Chat Endpoint
# ---------------------------------------------------------------------------


@app.post("/api/chat", response_model=ChatResponse, tags=["Chat"])
def chat(payload: ChatRequest, db: Session = Depends(get_db)) -> ChatResponse:
    """Retrieve relevant chunks from ChromaDB, generate an OpenAI answer, and save to MySQL."""
    session: ChatSession | None = None
    if payload.session_id:
        session = db.query(ChatSession).filter(ChatSession.id == payload.session_id).first()

    if session is None:
        title = payload.question.strip()[:60]
        session = ChatSession(title=title)
        db.add(session)
        db.commit()
        db.refresh(session)

    # Load recent conversation history for follow-up context
    prior_messages = (
        db.query(ChatMessage)
        .filter(ChatMessage.session_id == session.id)
        .order_by(ChatMessage.id.asc())
        .all()
    )
    history = [{"role": m.role, "content": m.content} for m in prior_messages]

    # Auto-title new sessions from the first user prompt
    if not prior_messages and session.title == "New Chat":
        session.title = payload.question.strip()[:60]

    try:
        rag = get_rag_service()
        raw_sources = rag.retrieve(
            question=payload.question,
            top_k=payload.top_k,
            doc_ids=payload.doc_ids,
        )
        answer = rag.generate_answer(
            question=payload.question,
            sources=raw_sources,
            history=history,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"RAG chat failed: {exc}") from exc

    user_msg = ChatMessage(session_id=session.id, role="user", content=payload.question)
    assistant_msg = ChatMessage(
        session_id=session.id,
        role="assistant",
        content=answer,
        sources_json=json.dumps(raw_sources),
    )
    session.updated_at = datetime.now(timezone.utc)
    db.add_all([user_msg, assistant_msg])
    db.commit()

    return ChatResponse(
        session_id=session.id,
        answer=answer,
        sources=[SourceChunk(**s) for s in raw_sources],
    )

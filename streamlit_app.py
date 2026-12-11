"""Streamlit frontend for the RAG Chatbot.

Supports two deployment modes automatically:
1. API Mode (recommended with Docker / FastAPI server):
   Set BACKEND_URL (e.g. http://localhost:8000 or your deployed FastAPI URL).
2. Standalone Mode (zero-config Streamlit Community Cloud deployment):
   Leave BACKEND_URL unset; Streamlit calls the RAG service and database directly
   using st.secrets (OPENAI_API_KEY and optional DATABASE_URL for MySQL).
"""

from datetime import datetime, timezone
import json
import os
import uuid
from typing import Any

import requests
import streamlit as st


# ---------------------------------------------------------------------------
# Bootstrap secrets into environment variables for Streamlit Community Cloud
# ---------------------------------------------------------------------------
def _sync_streamlit_secrets() -> None:
    try:
        for key in (
            "LLM_PROVIDER",
            "GEMINI_API_KEY",
            "GEMINI_CHAT_MODEL",
            "GEMINI_EMBEDDING_MODEL",
            "OPENAI_API_KEY",
            "OPENAI_CHAT_MODEL",
            "OPENAI_EMBEDDING_MODEL",
            "DATABASE_URL",
            "BACKEND_URL",
            "CHROMA_PERSIST_DIR",
        ):
            if key in st.secrets and not os.getenv(key):
                os.environ[key] = str(st.secrets[key])
    except Exception:
        pass


_sync_streamlit_secrets()
BACKEND_URL = os.getenv("BACKEND_URL", "").strip().rstrip("/")
USE_API = bool(BACKEND_URL)


# ---------------------------------------------------------------------------
# Data Access Layer (API Mode vs. Standalone Mode)
# ---------------------------------------------------------------------------
if not USE_API:
    from sqlalchemy import desc
    from backend.database import SessionLocal, init_db
    from backend.models import ChatMessage, ChatSession, Document
    from backend.rag_service import get_rag_service

    init_db()


def list_documents() -> list[dict[str, Any]]:
    if USE_API:
        resp = requests.get(f"{BACKEND_URL}/api/documents", timeout=30)
        resp.raise_for_status()
        return resp.json()

    with SessionLocal() as db:
        docs = db.query(Document).order_by(desc(Document.uploaded_at)).all()
        return [
            {
                "id": d.id,
                "filename": d.filename,
                "chunk_count": d.chunk_count,
                "file_size_bytes": d.file_size_bytes,
            }
            for d in docs
        ]


def upload_document(filename: str, content_type: str, file_bytes: bytes) -> dict[str, Any]:
    if USE_API:
        files = {"file": (filename, file_bytes, content_type)}
        resp = requests.post(f"{BACKEND_URL}/api/documents/upload", files=files, timeout=120)
        resp.raise_for_status()
        return resp.json()

    doc_id = str(uuid.uuid4())
    rag = get_rag_service()
    chunk_count = rag.index_document(doc_id=doc_id, filename=filename, file_bytes=file_bytes)
    with SessionLocal() as db:
        record = Document(
            id=doc_id,
            filename=filename,
            content_type=content_type,
            chunk_count=chunk_count,
            file_size_bytes=len(file_bytes),
        )
        db.add(record)
        db.commit()
        return {"id": record.id, "filename": record.filename, "chunk_count": record.chunk_count}


def delete_document(doc_id: str) -> None:
    if USE_API:
        resp = requests.delete(f"{BACKEND_URL}/api/documents/{doc_id}", timeout=30)
        resp.raise_for_status()
        return

    get_rag_service().delete_document(doc_id)
    with SessionLocal() as db:
        doc = db.query(Document).filter(Document.id == doc_id).first()
        if doc:
            db.delete(doc)
            db.commit()


def list_sessions() -> list[dict[str, Any]]:
    if USE_API:
        resp = requests.get(f"{BACKEND_URL}/api/sessions", timeout=30)
        resp.raise_for_status()
        return resp.json()

    with SessionLocal() as db:
        sessions = db.query(ChatSession).order_by(desc(ChatSession.updated_at)).all()
        return [{"id": s.id, "title": s.title} for s in sessions]


def create_session(title: str = "New Chat") -> dict[str, Any]:
    if USE_API:
        resp = requests.post(f"{BACKEND_URL}/api/sessions", json={"title": title}, timeout=30)
        resp.raise_for_status()
        return resp.json()

    with SessionLocal() as db:
        session = ChatSession(title=title)
        db.add(session)
        db.commit()
        db.refresh(session)
        return {"id": session.id, "title": session.title}


def delete_session(session_id: str) -> None:
    if USE_API:
        resp = requests.delete(f"{BACKEND_URL}/api/sessions/{session_id}", timeout=30)
        resp.raise_for_status()
        return

    with SessionLocal() as db:
        session = db.query(ChatSession).filter(ChatSession.id == session_id).first()
        if session:
            db.delete(session)
            db.commit()


def get_messages(session_id: str) -> list[dict[str, Any]]:
    if USE_API:
        resp = requests.get(f"{BACKEND_URL}/api/sessions/{session_id}/messages", timeout=30)
        resp.raise_for_status()
        return resp.json()

    with SessionLocal() as db:
        msgs = (
            db.query(ChatMessage)
            .filter(ChatMessage.session_id == session_id)
            .order_by(ChatMessage.id.asc())
            .all()
        )
        return [
            {
                "role": m.role,
                "content": m.content,
                "sources": json.loads(m.sources_json) if m.sources_json else [],
            }
            for m in msgs
        ]


def send_chat(
    session_id: str | None,
    question: str,
    doc_ids: list[str] | None,
    top_k: int,
) -> dict[str, Any]:
    if USE_API:
        payload = {
            "session_id": session_id,
            "question": question,
            "doc_ids": doc_ids or None,
            "top_k": top_k,
        }
        resp = requests.post(f"{BACKEND_URL}/api/chat", json=payload, timeout=120)
        resp.raise_for_status()
        return resp.json()

    with SessionLocal() as db:
        session = (
            db.query(ChatSession).filter(ChatSession.id == session_id).first()
            if session_id
            else None
        )
        if session is None:
            session = ChatSession(title=question.strip()[:60])
            db.add(session)
            db.commit()
            db.refresh(session)

        prior = (
            db.query(ChatMessage)
            .filter(ChatMessage.session_id == session.id)
            .order_by(ChatMessage.id.asc())
            .all()
        )
        if not prior and session.title == "New Chat":
            session.title = question.strip()[:60]

        history = [{"role": m.role, "content": m.content} for m in prior]
        rag = get_rag_service()
        sources = rag.retrieve(question=question, top_k=top_k, doc_ids=doc_ids or None)
        answer = rag.generate_answer(question=question, sources=sources, history=history)

        db.add_all(
            [
                ChatMessage(session_id=session.id, role="user", content=question),
                ChatMessage(
                    session_id=session.id,
                    role="assistant",
                    content=answer,
                    sources_json=json.dumps(sources),
                ),
            ]
        )
        session.updated_at = datetime.now(timezone.utc)
        db.commit()
        return {"session_id": session.id, "answer": answer, "sources": sources}


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="RAG Document Chatbot",
    page_icon="📚",
    layout="wide",
)

st.title("📚 RAG Document Chatbot")
st.caption("Powered by OpenAI · ChromaDB · FastAPI · MySQL · Streamlit")

if "active_session_id" not in st.session_state:
    st.session_state.active_session_id = None


def _render_sources(sources: list[dict[str, Any]]) -> None:
    if not sources:
        return
    with st.expander(f"View {len(sources)} retrieved source(s)", expanded=False):
        for idx, src in enumerate(sources, start=1):
            page_info = f" · Page {src['page']}" if src.get("page") else ""
            score_pct = int(round(float(src.get("score", 0.0)) * 100))
            st.markdown(
                f"**{idx}. {src['filename']}** "
                f"(Chunk {src['chunk_index']}{page_info} · Relevance: {score_pct}%)"
            )
            st.info(src["excerpt"])


with st.sidebar:
    mode_label = f"FastAPI (`{BACKEND_URL}`)" if USE_API else "Standalone (Direct Python)"
    st.caption(f"Mode: {mode_label}")

    # --- Document Upload Section ---
    st.subheader("1. Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload PDF, TXT, or Markdown files",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )
    if uploaded_files and st.button("Index Uploaded Files", use_container_width=True, type="primary"):
        indexed_any = False
        for uf in uploaded_files:
            with st.spinner(f"Indexing {uf.name}..."):
                try:
                    result = upload_document(
                        filename=uf.name,
                        content_type=uf.type or "application/octet-stream",
                        file_bytes=uf.getvalue(),
                    )
                    st.success(f"Indexed {result['filename']} ({result['chunk_count']} chunks)")
                    indexed_any = True
                except Exception as exc:
                    st.error(f"Failed to index {uf.name}: {exc}")
        if indexed_any:
            st.rerun()

    # --- Indexed Documents Section ---
    st.subheader("2. Knowledge Base")
    try:
        docs = list_documents()
    except Exception as exc:
        st.error(f"Could not load documents: {exc}")
        docs = []

    selected_doc_ids: list[str] = []
    if docs:
        doc_options = {f"{d['filename']} ({d['chunk_count']} chunks)": d["id"] for d in docs}
        chosen_labels = st.multiselect(
            "Filter search to specific documents (optional)",
            options=list(doc_options.keys()),
            default=[],
        )
        selected_doc_ids = [doc_options[label] for label in chosen_labels]

        with st.expander("Manage indexed documents", expanded=False):
            for d in docs:
                col1, col2 = st.columns([4, 1])
                col1.write(f"📄 {d['filename']}")
                if col2.button("🗑️", key=f"del_doc_{d['id']}", help=f"Delete {d['filename']}"):
                    try:
                        delete_document(d["id"])
                        st.rerun()
                    except Exception as exc:
                        st.error(str(exc))
    else:
        st.info("No documents indexed yet. Upload one above to begin.")

    top_k = st.slider("Chunks to retrieve (Top-K)", min_value=1, max_value=10, value=4)

    # --- Chat Sessions Section ---
    st.subheader("3. Chat Sessions")
    if st.button("+ New Chat", use_container_width=True):
        try:
            created = create_session("New Chat")
            st.session_state.active_session_id = created["id"]
            st.rerun()
        except Exception as exc:
            st.error(f"Could not create session: {exc}")

    try:
        sessions = list_sessions()
    except Exception as exc:
        st.error(f"Could not load sessions: {exc}")
        sessions = []

    if sessions and st.session_state.active_session_id is None:
        st.session_state.active_session_id = sessions[0]["id"]

    for sess in sessions:
        col_a, col_b = st.columns([4, 1])
        is_active = sess["id"] == st.session_state.active_session_id
        btn_type = "primary" if is_active else "secondary"
        if col_a.button(
            sess["title"][:32],
            key=f"sess_{sess['id']}",
            use_container_width=True,
            type=btn_type,
        ):
            st.session_state.active_session_id = sess["id"]
            st.rerun()
        if col_b.button("✕", key=f"del_sess_{sess['id']}", help="Delete chat"):
            try:
                delete_session(sess["id"])
                if st.session_state.active_session_id == sess["id"]:
                    st.session_state.active_session_id = None
                st.rerun()
            except Exception as exc:
                st.error(str(exc))


# --- Main Chat Interface ---
messages: list[dict[str, Any]] = []
if st.session_state.active_session_id:
    try:
        messages = get_messages(st.session_state.active_session_id)
    except Exception as exc:
        st.error(f"Could not load chat history: {exc}")

for msg in messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            _render_sources(msg["sources"])

if prompt := st.chat_input("Ask a question about your uploaded documents..."):
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents and generating answer..."):
            try:
                response = send_chat(
                    session_id=st.session_state.active_session_id,
                    question=prompt,
                    doc_ids=selected_doc_ids,
                    top_k=top_k,
                )
                st.session_state.active_session_id = response["session_id"]
                st.markdown(response["answer"])
                _render_sources(response.get("sources", []))
            except Exception as exc:
                st.error(f"Error: {exc}")

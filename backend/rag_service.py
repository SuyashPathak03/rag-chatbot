"""Core RAG pipeline supporting both Gemini API and OpenAI API with ChromaDB retrieval."""

from dataclasses import dataclass
import io
import os
import re
from typing import Any

import chromadb
from pypdf import PdfReader

from backend.config import get_settings


SYSTEM_PROMPT = """You are a helpful, accurate document assistant.
Answer the user's question using ONLY the retrieved document excerpts below.
- Cite sources inline using the format [Filename, Chunk #] when making factual claims.
- If the retrieved context does not contain enough information to answer, clearly say so instead of guessing.
- Keep answers concise, clear, and well-structured."""


@dataclass
class TextChunk:
    text: str
    chunk_index: int
    page: int | None = None


def extract_pages(file_bytes: bytes, filename: str) -> list[tuple[int | None, str]]:
    """Extract text from PDF, TXT, or Markdown files as (page_number, text) pairs."""
    ext = os.path.splitext(filename.lower())[1]
    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(file_bytes))
        pages: list[tuple[int | None, str]] = []
        for idx, page in enumerate(reader.pages, start=1):
            content = (page.extract_text() or "").strip()
            if content:
                pages.append((idx, content))
        return pages

    if ext in {".txt", ".md", ".markdown"}:
        text = file_bytes.decode("utf-8", errors="ignore").strip()
        return [(None, text)] if text else []

    raise ValueError(f"Unsupported file type '{ext}'. Supported types: .pdf, .txt, .md")


def chunk_text(text: str, chunk_size: int = 800, chunk_overlap: int = 150) -> list[str]:
    """Split text into overlapping character chunks, preferring paragraph/sentence boundaries."""
    cleaned = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    text_len = len(cleaned)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            for sep in ("\n\n", "\n", ". ", "? ", "! ", " "):
                split_pos = cleaned.rfind(sep, start + chunk_size // 2, end)
                if split_pos != -1:
                    end = split_pos + len(sep)
                    break

        segment = cleaned[start:end].strip()
        if segment:
            chunks.append(segment)

        if end >= text_len:
            break
        start = max(end - chunk_overlap, start + 1)

    return chunks


def build_chunks_from_file(
    file_bytes: bytes,
    filename: str,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[TextChunk]:
    """Extract and chunk a file into indexed TextChunk objects."""
    pages = extract_pages(file_bytes, filename)
    all_chunks: list[TextChunk] = []
    running_index = 0

    for page_num, page_text in pages:
        for piece in chunk_text(page_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap):
            all_chunks.append(TextChunk(text=piece, chunk_index=running_index, page=page_num))
            running_index += 1

    return all_chunks


class RAGService:
    """Manages ChromaDB vector storage and Gemini or OpenAI embedding/chat calls."""

    def __init__(self) -> None:
        self.settings = get_settings()
        gemini_key = os.getenv("GEMINI_API_KEY") or self.settings.gemini_api_key
        openai_key = os.getenv("OPENAI_API_KEY") or self.settings.openai_api_key
        provider = (os.getenv("LLM_PROVIDER") or self.settings.llm_provider).strip().lower()

        if provider == "auto":
            provider = "gemini" if gemini_key else "openai"

        self.provider = provider
        self.gemini_client = None
        self.openai_client = None

        if self.provider == "gemini":
            if not gemini_key:
                raise ValueError("GEMINI_API_KEY is missing. Add it in Streamlit Secrets or .env.")
            from google import genai
            self.gemini_client = genai.Client(api_key=gemini_key)
        elif self.provider == "openai":
            if not openai_key:
                raise ValueError("OPENAI_API_KEY is missing. Add it in Streamlit Secrets or .env.")
            from openai import OpenAI
            self.openai_client = OpenAI(api_key=openai_key)
        else:
            raise ValueError(f"Unsupported LLM_PROVIDER '{self.provider}'. Use 'gemini' or 'openai'.")

        os.makedirs(self.settings.chroma_persist_dir, exist_ok=True)
        self.chroma_client = chromadb.PersistentClient(path=self.settings.chroma_persist_dir)
        # Keep separate collections per provider so embedding dimensions never collide
        collection_name = f"{self.settings.chroma_collection}_{self.provider}"
        self.collection = self.chroma_client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings using Gemini or OpenAI."""
        if not texts:
            return []

        if self.provider == "gemini":
            model_name = os.getenv("GEMINI_EMBEDDING_MODEL") or self.settings.gemini_embedding_model
            vectors: list[list[float]] = []
            # Batch up to 50 chunks per request
            for i in range(0, len(texts), 50):
                batch = texts[i : i + 50]
                res = self.gemini_client.models.embed_content(
                    model=model_name,
                    contents=batch,
                )
                vectors.extend([list(emb.values) for emb in res.embeddings])
            return vectors

        model_name = os.getenv("OPENAI_EMBEDDING_MODEL") or self.settings.openai_embedding_model
        response = self.openai_client.embeddings.create(model=model_name, input=texts)
        return [item.embedding for item in response.data]

    def index_document(self, doc_id: str, filename: str, file_bytes: bytes) -> int:
        """Parse, chunk, embed, and store a document in ChromaDB. Returns chunk count."""
        chunks = build_chunks_from_file(
            file_bytes=file_bytes,
            filename=filename,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        if not chunks:
            raise ValueError(f"No readable text could be extracted from '{filename}'.")

        texts = [c.text for c in chunks]
        embeddings = self.embed_texts(texts)
        ids = [f"{doc_id}_{c.chunk_index}" for c in chunks]
        metadatas = [
            {
                "doc_id": doc_id,
                "filename": filename,
                "chunk_index": c.chunk_index,
                "page": c.page if c.page is not None else -1,
            }
            for c in chunks
        ]

        self.collection.add(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        return len(chunks)

    def delete_document(self, doc_id: str) -> None:
        """Remove all vector chunks belonging to a document ID."""
        self.collection.delete(where={"doc_id": doc_id})

    def count_chunks(self) -> int:
        """Return total indexed vector chunks in ChromaDB."""
        return self.collection.count()

    def retrieve(
        self,
        question: str,
        top_k: int | None = None,
        doc_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve the most relevant chunks for a user query."""
        total = self.collection.count()
        if total == 0:
            return []

        k = min(top_k or self.settings.top_k, total)
        query_embedding = self.embed_texts([question])[0]

        where_filter: dict[str, Any] | None = None
        if doc_ids:
            where_filter = {"doc_id": doc_ids[0]} if len(doc_ids) == 1 else {"doc_id": {"$in": doc_ids}}

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        sources: list[dict[str, Any]] = []
        for doc_text, meta, dist in zip(docs, metas, distances):
            page_val = meta.get("page", -1)
            similarity = max(0.0, min(1.0, 1.0 - float(dist)))
            sources.append(
                {
                    "doc_id": str(meta.get("doc_id", "")),
                    "filename": str(meta.get("filename", "unknown")),
                    "chunk_index": int(meta.get("chunk_index", 0)),
                    "page": int(page_val) if isinstance(page_val, int) and page_val > 0 else None,
                    "score": round(similarity, 4),
                    "excerpt": doc_text,
                }
            )
        return sources

    def generate_answer(
        self,
        question: str,
        sources: list[dict[str, Any]],
        history: list[dict[str, str]] | None = None,
    ) -> str:
        """Generate a grounded response using Gemini or OpenAI."""
        if not sources:
            return (
                "I couldn't find any indexed documents to search yet. "
                "Please upload a PDF, TXT, or Markdown file in the sidebar first."
            )

        context_blocks: list[str] = []
        for src in sources:
            page_str = f", Page {src['page']}" if src.get("page") else ""
            header = f"[{src['filename']}, Chunk {src['chunk_index']}{page_str}]"
            context_blocks.append(f"{header}\n{src['excerpt']}")
        context_text = "\n\n---\n\n".join(context_blocks)

        user_prompt = f"Retrieved Document Context:\n{context_text}\n\nQuestion: {question}"

        if self.provider == "gemini":
            from google.genai import types

            model_name = os.getenv("GEMINI_CHAT_MODEL") or self.settings.gemini_chat_model
            history_lines = []
            if history:
                for msg in history[-6:]:
                    if msg.get("role") in {"user", "assistant"}:
                        role_label = "User" if msg["role"] == "user" else "Assistant"
                        history_lines.append(f"{role_label}: {msg['content']}")
            full_prompt = (
                "Conversation History:\n" + "\n".join(history_lines) + "\n\n" + user_prompt
                if history_lines
                else user_prompt
            )
            response = self.gemini_client.models.generate_content(
                model=model_name,
                contents=full_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0.2,
                ),
            )
            return (response.text or "").strip()

        model_name = os.getenv("OPENAI_CHAT_MODEL") or self.settings.openai_chat_model
        messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        if history:
            for msg in history[-6:]:
                if msg.get("role") in {"user", "assistant"}:
                    messages.append({"role": msg["role"], "content": msg["content"]})
        messages.append({"role": "user", "content": user_prompt})

        completion = self.openai_client.chat.completions.create(
            model=model_name,
            messages=messages,
            temperature=0.2,
        )
        return (completion.choices[0].message.content or "").strip()


_rag_service_instance: RAGService | None = None


def get_rag_service() -> RAGService:
    """Lazy singleton accessor for RAGService."""
    global _rag_service_instance
    if _rag_service_instance is None:
        _rag_service_instance = RAGService()
    return _rag_service_instance

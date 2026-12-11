# RAG Document Chatbot (OpenAI + ChromaDB + FastAPI + MySQL + Streamlit)

A full-stack Retrieval-Augmented Generation (RAG) chatbot that lets users upload PDF, TXT, and Markdown documents, indexes them into **ChromaDB** using **OpenAI** embeddings, stores chat history and document metadata in **MySQL**, exposes a clean **FastAPI** backend, and provides an interactive **Streamlit** UI ready for Docker or Streamlit Community Cloud deployment.

## Architecture

```mermaid
flowchart LR
    U["User (Browser)"] --> ST["Streamlit UI (streamlit_app.py)"]
    ST -->|REST API| API["FastAPI Backend (backend/main.py)"]
    API --> RAG["RAG Service (OpenAI + Chunking)"]
    RAG --> CHROMA["ChromaDB (Vector Store)"]
    API --> MYSQL["MySQL 8.0 (Documents & Chat History)"]
```

## Features

- **Document Ingestion**: Upload `.pdf`, `.txt`, and `.md` files with automatic paragraph/sentence-aware chunking and overlap.
- **Semantic Retrieval**: Cosine-similarity vector search in **ChromaDB** powered by OpenAI `text-embedding-3-small`, with optional per-document filtering and configurable Top-K.
- **Grounded Answers with Citations**: OpenAI `gpt-4o-mini` answers strictly from retrieved excerpts and returns expandable source cards with filename, chunk index, page number, and relevance score.
- **MySQL Persistence**: Stores uploaded document metadata, multi-session chat threads, and message history (including serialized citations) via SQLAlchemy + PyMySQL.
- **Dual-Mode Streamlit UI**:
  - **API Mode**: Talks to the FastAPI backend (`BACKEND_URL=http://localhost:8000` or your hosted FastAPI URL).
  - **Standalone Mode**: Runs directly on Streamlit Community Cloud with zero extra backend hosting required when `BACKEND_URL` is left blank.
- **Dockerized**: Ready-to-run `Dockerfile` and `docker-compose.yml` spinning up MySQL 8.0, FastAPI, and Streamlit together.

## Project Structure

```text
rag-chatbot/
├── backend/
│   ├── __init__.py
│   ├── config.py           # Environment & Pydantic settings
│   ├── database.py         # SQLAlchemy engine (MySQL + SQLite fallback)
│   ├── main.py             # FastAPI REST endpoints
│   ├── models.py           # ORM tables: documents, chat_sessions, chat_messages
│   ├── rag_service.py      # PDF/TXT/MD parsing, chunking, OpenAI & ChromaDB
│   └── schemas.py          # Pydantic request/response models
├── sql/
│   └── init.sql            # MySQL schema initialization script
├── sample_docs/
│   └── company_handbook.md # Sample document for quick testing
├── tests/
│   └── test_rag_utils.py   # Unit tests for parsing & chunking
├── .streamlit/
│   ├── config.toml         # Streamlit theme & server config
│   └── secrets.toml.example
├── streamlit_app.py        # Streamlit frontend (API Mode & Standalone Mode)
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
└── .gitignore
```

## Quick Start with Docker Compose (Recommended)

1. Copy `.env.example` to `.env` and add your OpenAI API key:
   ```bash
   cp .env.example .env
   ```
   Edit `.env` and set `OPENAI_API_KEY=sk-...`.

2. Start MySQL, FastAPI, and Streamlit:
   ```bash
   docker compose up --build
   ```

3. Open the services:
   - **Streamlit UI**: http://localhost:8501
   - **FastAPI Docs (Swagger)**: http://localhost:8000/docs
   - **Health Check**: http://localhost:8000/health

4. Test immediately by uploading `sample_docs/company_handbook.md` in the sidebar and asking: *"What is the remote work policy and learning stipend?"*

## Local Development (Without Docker)

1. Create a virtual environment and install dependencies:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. Configure `.env`:
   ```bash
   cp .env.example .env
   ```
   Set `OPENAI_API_KEY` and your MySQL `DATABASE_URL` (e.g. `mysql+pymysql://rag_user:rag_password@localhost:3306/rag_chatbot`).
   Initialize the MySQL database once using `sql/init.sql`:
   ```bash
   mysql -u root -p < sql/init.sql
   ```

3. Start the FastAPI backend (Terminal 1):
   ```bash
   uvicorn backend.main:app --reload --port 8000
   ```

4. Start the Streamlit frontend (Terminal 2):
   ```bash
   BACKEND_URL=http://localhost:8000 streamlit run streamlit_app.py
   ```

5. Run unit tests:
   ```bash
   pytest
   ```

## FastAPI Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Check MySQL connectivity and ChromaDB chunk count |
| `POST` | `/api/documents/upload` | Upload & index a `.pdf`, `.txt`, or `.md` file |
| `GET` | `/api/documents` | List all indexed documents |
| `DELETE` | `/api/documents/{doc_id}` | Remove vectors from ChromaDB and metadata from MySQL |
| `POST` | `/api/sessions` | Create a new chat session |
| `GET` | `/api/sessions` | List chat sessions |
| `GET` | `/api/sessions/{session_id}/messages` | Get full message history & sources |
| `DELETE` | `/api/sessions/{session_id}` | Delete a chat session and its messages |
| `POST` | `/api/chat` | Retrieve top-K chunks, generate grounded answer, persist turn |

## Push to GitHub

From inside the unzipped `rag-chatbot` folder:

```bash
git init
git add .
git commit -m "Initial commit: RAG chatbot with OpenAI, ChromaDB, FastAPI, MySQL, and Streamlit"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo-name>.git
git push -u origin main
```

> Never commit your `.env` file or `.streamlit/secrets.toml` — both are already listed in `.gitignore`.

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub (steps above).
2. Go to [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Select your GitHub repository, branch (`main`), and main file path: `streamlit_app.py`.
4. Open **Advanced settings -> Secrets** and paste:
   ```toml
   OPENAI_API_KEY = "sk-your-openai-api-key-here"
   OPENAI_CHAT_MODEL = "gpt-4o-mini"
   OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"

   # Option A (Fastest): leave blank to run Standalone Mode on Streamlit Cloud
   BACKEND_URL = ""
   # Optional: paste a hosted MySQL URL (Aiven, TiDB Cloud, Railway)
   DATABASE_URL = ""

   # Option B (Full Split Architecture): deploy the Dockerfile to Render/Railway
   # and set BACKEND_URL = "https://your-fastapi-service.onrender.com"
   ```
5. Click **Deploy!**

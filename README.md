# Semantic-RAG-PDF-Assistant

A production-grade, context-aware **Retrieval-Augmented Generation (RAG) API** built with **FastAPI**, the official **Google GenAI SDK (`google-genai`)**, **Gemini embeddings (`gemini-embedding-001`)**, and **Gemini Structured Outputs** (`gemini-4-hydrogen`) for grounded, citation-backed PDF Q&A.

> **Model Note:** Per current Google GenAI SDK standards, `gemini-4-hydrogen` is configured as the default generation model (replacing legacy `gemini-2.5-flash`) using the Interactions API (`client.aio.interactions.create`) with `response_format` JSON Schema enforcement. Both models remain configurable via `.env`.

---

## Architecture

```mermaid
flowchart LR
    U[User / Client UI] -->|Upload PDF| D["/api/v1/documents/upload"]
    D --> P["PDFProcessor (PyMuPDF)<br/>Page & Heading Chunking"]
    P --> E1["EmbeddingService<br/>gemini-embedding-001<br/>(RETRIEVAL_DOCUMENT)"]
    E1 --> VS["Persistent Vector Store<br/>FAISS IndexFlatIP / NumPy"]

    U -->|Ask Question| C["/api/v1/chat/{ask,conversational,stream}"]
    C --> SM["SessionMemoryManager"]
    C --> E2["EmbeddingService<br/>(RETRIEVAL_QUERY)"]
    E2 --> VS
    VS -->|Top-K Chunks + Scores| RAG["RAGEngine<br/>Context Assembly & Grounding"]
    SM --> RAG
    RAG -->|Interactions API + JSON Schema| G["Gemini (gemini-4-hydrogen)"]
    G -->|Verified Answer + Citations| U
```

---

## Features

- **Page & Section-Aware PDF Parsing:** Extracts clean text per page with `PyMuPDF` (`fitz`), detects headings via font sizes/styles/numbering, and applies recursive overlap-aware chunking (`chunk_size`, `chunk_overlap`).
- **Gemini Vector Embeddings:** Uses `gemini-embedding-001` with task-specific embeddings (`RETRIEVAL_DOCUMENT` vs `RETRIEVAL_QUERY`), configurable output dimensionality (`768` / `1536` / `3072`), batching, L2 normalization, and exponential-backoff retries.
- **Modular Persistent Vector Store:** Abstract `BaseVectorStore` repository interface with:
  - `FaissVectorStore` (`faiss.IndexFlatIP` + atomic JSON metadata persistence)
  - `NumpyVectorStore` (zero-C++-dependency cosine similarity fallback)
- **Strict Grounding & Structured Citations:** Uses Gemini Structured Outputs (`response_format` with `GroundedRAGOutput.model_json_schema()`) to return deterministic JSON answers, inline `[1]` citation markers, verified page/section/excerpt citations, confidence scores, and explicit refusal when context is missing.
- **Multi-Turn & Streaming Q&A:** Stateless `/ask`, session-aware `/conversational`, and real-time Server-Sent Events `/stream` endpoints.
- **Built-in Web Playground:** Lightweight Tailwind/JS single-page app served at `/` with PDF drag-and-drop, document chunk inspector, scope filtering, and clickable citations.

---

## Quickstart

### 1. Local Setup (Python 3.11+)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# Edit .env and set GEMINI_API_KEY=...
```

Run the API server:

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Open:
- Web UI: `http://localhost:8000`
- Swagger / OpenAPI: `http://localhost:8000/docs`

### 2. Docker Compose

```bash
cp .env.example .env
# Set GEMINI_API_KEY in .env
docker compose up --build
```

### 3. Deploy on Render (No Docker Required)

1. Create a **New Web Service** on Render connected to this GitHub repository (Language: **Python 3** — `.python-version` pins Python `3.12`).
2. **Build Command:** `pip install -r requirements.txt`
3. **Start Command:** `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
4. **Health Check Path:** `/api/v1/health`
5. **Environment Variables:**
   - `GEMINI_API_KEY` = your Gemini API key
   - `GEMINI_GENERATION_MODEL` = `gemini-4-hydrogen` (or `gemini-3.5-flash-lite` if needed during high-traffic periods)

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/v1/health` | Service status, model config, and indexed chunk counts |
| `POST` | `/api/v1/documents/upload` | Upload, parse, embed, and persist a PDF |
| `GET` | `/api/v1/documents` | List all indexed PDF documents |
| `GET` | `/api/v1/documents/{document_id}` | Inspect document metadata and all extracted chunks |
| `DELETE` | `/api/v1/documents/{document_id}` | Delete a document, its file, and its embeddings |
| `POST` | `/api/v1/chat/ask` | Single-turn grounded Q&A with structured citations |
| `POST` | `/api/v1/chat/conversational` | Multi-turn Q&A with `session_id` history |
| `POST` | `/api/v1/chat/stream` | SSE streaming response with incremental text & final citations |
| `GET` | `/api/v1/chat/sessions/{session_id}` | Retrieve conversation history for a session |
| `DELETE` | `/api/v1/chat/sessions/{session_id}` | Clear conversation history for a session |

### Example `curl` Usage

```bash
# 1. Upload a PDF
curl -X POST http://localhost:8000/api/v1/documents/upload \
  -F "file=@./sample.pdf"

# 2. Ask a single-turn grounded question
curl -X POST http://localhost:8000/api/v1/chat/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the key findings on page 2?", "top_k": 5}'

# 3. Multi-turn conversational follow-up
curl -X POST http://localhost:8000/api/v1/chat/conversational \
  -H "Content-Type: application/json" \
  -d '{"session_id": "demo-session", "question": "Summarize the methodology section."}'
```

---

## Running Tests

```bash
.venv/bin/pytest -v
```

# Enterprise Document Q&A Assistant

A full-stack hybrid RAG application for asking questions on a user-provided document collection. It retrieves relevant passages, generates answers with citations, and displays retrieval scores and per-stage latency. The pipeline is developed directly with Python without LangChain or LlamaIndex.

**Stack:** React, Vite, FastAPI, OpenAI, Qdrant, rank-bm25, Sentence Transformers, PyTorch and Docker.

## Architecture

```mermaid
flowchart TD
    A[Local documents] --> B[Load and chunk]
    B --> C[OpenAI embeddings]
    C --> D[Local JSON artifact]
    D --> E[Qdrant indexing]
    D --> F[BM25 index at API startup]
    G[React question] --> H[FastAPI]
    H --> I[Query embedding and Qdrant search]
    H --> J[BM25 search]
    E -.-> I
    F -.-> J
    I --> K[Weighted RRF]
    J --> K
    K --> L[Cross-encoder reranking]
    L --> M[Grounded OpenAI generation]
    M --> N[Answer, sources and diagnostics]
```

Dense retrieval returns up to 10 candidates; BM25 returns up to 5. Weighted reciprocal rank fusion (dense weight 3, BM25 weight 1, constant 10) selects up to 5 candidates for MiniLM cross-encoder reranking. The user selects 1–5 final sources (default 3). If hybrid retrieval or reranking fails, the service attempts dense-only retrieval.

## Getting started

Requirements: Python 3.11, Node.js 22.12+ (or a compatible newer release), npm, Docker with Compose, and an OpenAI API key.

### 1. Backend setup

From the repository root:

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

On macOS/Linux, activate with `source .venv/bin/activate` and copy with `cp .env.example .env`. Set your `OPENAI_API_KEY` in `backend/.env`. The default generation model is `gpt-5.4-nano`; change `OPENAI_GENERATION_MODEL` if needed. Keep the embedding model (`text-embedding-3-small`) consistent across indexing and retrieval.

### 2. Prepare your knowledge base

 Put your `.md`, text-based `.pdf` or `.docx` files in `backend/knowledge_base/`. Use distinct filenames (including stems) and unique section headings within each file.PDFs are split by page and DOCX by headings. Keep passages reasonably short; scanned PDFs, images, complex tables and arbitrarily long sections are not supported reliably.

From `backend/`, run:

```powershell
python run_indexing.py
docker compose up -d
python run_qdrant_indexing.py
```

The first script produces `data/vector_store.json` (text, metadata and vectors). Compose starts local Qdrant; the second script creates the configured collection and uploads the artifact without regenerating embeddings. See [the local Qdrant dashboard](http://localhost:6333/dashboard).

To use Qdrant Cloud instead, skip Compose and set `QDRANT_URL` to your cluster endpoint and `QDRANT_API_KEY` to your database key with indexing permissions. Use an unused `QDRANT_COLLECTION`. To update documents, stop the API, rerun indexing, then explicitly run `python run_qdrant_indexing.py --replace` and restart the API. **`--replace` deletes the configured collection before rebuilding it.** Do not use it on a collection you need to preserve. The JSON artifact and Qdrant collection must describe the same corpus.

### 3. Start the API and frontend

From `backend/`:

```powershell
python -m uvicorn app.main:app --reload
```

The API builds the BM25 index and loads the cross-encoder on startup (first use downloads model weights). See [API docs](http://127.0.0.1:8000/docs) and [health](http://127.0.0.1:8000/health).

In a separate terminal, from from `frontend/`:

```powershell
npm ci
Copy-Item .env.example .env
npm run dev
```

Use `cp .env.example .env` on macOS/Linux. Open [the React app](http://localhost:5173). Ask a question supported by your documents. The frontend uses `VITE_API_BASE_URL`; if hosting it elsewhere, update that URL and the backend's `CORS_ORIGINS` accordingly.

`POST /api/v1/questions` accepts a JSON body such as `{"question": "How many paid annual leaves are full-time employees entitled to?", "top_k": 3}`. The response includes sources, retrieved-source metadata, the generation model, retrieval backend and latency. Stop both development servers with Ctrl+C; `docker compose down` (from `backend/`) stops local Qdrant without deleting its bind-mounted storage.

## Tests and evaluation

Run `python -m pytest -v` from `backend/` for corpus-independent automated tests using synthetic inputs and mocked services. From `frontend/`, run `npm run lint` and `npm run build`.

For corpus-specific retrieval and answer evaluation, see [Evaluation guide](backend/evaluation-guide.md). The scripts compare dense, BM25, weighted hybrid and reranked retrieval and check answer citation/refusal behavior. The original benchmark data and results are not included.

## Privacy and limitations

Document text is sent to OpenAI during embedding generation; queries and selected passages are sent during answer generation. Qdrant stores chunk text and metadata alongside embeddings. Use only data you are authorized to process and send to these services. Generated artifacts, documents, evaluation cases and credentials are local-only by default; keep any custom paths outside Git as well.

This is a single-corpus development application, not a production enterprise service. It has no authentication, per-user access control, rate limiting or document-level permissions. Keep the dev servers local. Citations and refusal behavior are model-dependent and do not guarantee correctness. Documents are indexed offline; updates require reindexing and API restart.

The optional backend `Dockerfile` builds a CPU-only API image without your corpus. To run it, mount the generated artifact directory at `/app/data` (read-only, readable by UID 10001) and supply backend environment variables at runtime. Set `QDRANT_URL` to an endpoint reachable from the container (not its own localhost). The local Python API setup above is the primary workflow.

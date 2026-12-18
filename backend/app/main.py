import logging
import os

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.rag.embeddings import EMBEDDING_MODEL
from app.rag.generator import GENERATION_MODEL
from app.rag.qdrant_store import (
    create_qdrant_client,
)
from app.rag.service import answer_question
from app.rag.bm25_retriever import (
    create_bm25_index,
)
from app.rag.reranker import (
    create_reranker,
)
from app.rag.vector_store import (
    load_vector_store,
)

load_dotenv()

logger = logging.getLogger(__name__)

QDRANT_URL = os.getenv(
    "QDRANT_URL",
    "http://localhost:6333",
)

QDRANT_API_KEY = (
    os.getenv("QDRANT_API_KEY", "").strip()
    or None
)


QDRANT_COLLECTION = os.getenv(
    "QDRANT_COLLECTION",
    "enterprise_documents",
)

VECTOR_STORE_PATH = os.getenv(
    "VECTOR_STORE_PATH",
    "data/vector_store.json",
)

CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS",
        (
            "http://localhost:5173,"
            "http://127.0.0.1:5173"
            # consecutive string literals inside parentheses are automatically merged into a single string
            # so the fallback value is actually just one long string
        ),
    ).split(",")
    if origin.strip()
]

# Initialize shared retrieval resources once at startup rather than recreating them for every request.
qdrant_client = create_qdrant_client(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY,
)

vector_store = load_vector_store(
    VECTOR_STORE_PATH
)

if vector_store["embedding_model"] != EMBEDDING_MODEL:
    raise ValueError("Embedding model mismatch. Run python run_indexing.py and reindex Qdrant.")

bm25_index = create_bm25_index(
    vector_store["chunks"]
)

reranker = create_reranker()

app = FastAPI(
    title="Enterprise Document Q&A Assistant",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class QuestionRequest(BaseModel):
    """
    Data accepted by the question-answering endpoint.
    """

    question: str = Field(
        min_length=1,
        description=(
            "Question to answer from the indexed documents."
        ),
    )

    top_k: int = Field(
        default=3,
        ge=1,
        le=5,
        description=(
            "Number of reranked document chunks provided to the generation model."
        ),
    )


class SourceResponse(BaseModel):
    """
    Metadata and retrieval diagnostics for one source.
    """

    source_number: int
    chunk_id: str
    document_name: str
    document_title: str
    section_title: str

    similarity_score: float | None = None
    reranker_score: float | None = None
    rrf_score: float | None = None
    dense_score: float | None = None
    bm25_score: float | None = None

    pre_rerank_rank: int | None = None
    dense_rank: int | None = None
    bm25_rank: int | None = None

    retrieval_sources: list[str] = Field(
        default_factory=list
    )

class LatencyResponse(BaseModel):
    """
    Pipeline-stage latency measurements in
    milliseconds.
    """

    dense_retrieval: float
    bm25_and_fusion: float
    reranking: float
    llm_generation: float
    total: float

class QuestionResponse(BaseModel):
    """
    Final API response returned to the client.
    """

    question: str
    answer: str
    sources: list[SourceResponse]
    retrieval_backend: str
    generation_model: str
    latency_ms: LatencyResponse


@app.get("/health")
def health_check() -> dict:
    """
    Verify that the API process is running.
    """
    return {
        "status": "ok",
    }


@app.post(
    "/api/v1/questions",
    response_model=QuestionResponse,
)
def ask_question(
    request: QuestionRequest,
) -> QuestionResponse:
    """
    Answer a question using the Qdrant-backed RAG pipeline.
    """
    try:
        result = answer_question(
            question=request.question,
            client=qdrant_client,
            collection_name=QDRANT_COLLECTION,
            bm25_index=bm25_index,
            reranker=reranker,
            top_k=request.top_k,
            embedding_model=EMBEDDING_MODEL,
            generation_model=GENERATION_MODEL,
        )

        return QuestionResponse(**result)

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        logger.exception(
            "The RAG question-answering request failed."
        )

        raise HTTPException(
            status_code=500,
            detail=(
                "The question could not be answered."
            ),
        ) from exc

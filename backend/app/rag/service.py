import logging

from qdrant_client import QdrantClient
from sentence_transformers import CrossEncoder
from time import perf_counter

from app.rag.bm25_retriever import (
    BM25Index,
)
from app.rag.embeddings import (
    EMBEDDING_MODEL,
)
from app.rag.generator import (
    GENERATION_MODEL,
    generate_grounded_answer,
)
from app.rag.hybrid_retriever import (
    retrieve_chunks_hybrid,
)
from app.rag.qdrant_retriever import (
    retrieve_chunks_from_qdrant,
)
from app.rag.reranker import (
    rerank_chunks,
)


logger = logging.getLogger(__name__)

# Retrieve a broader set of candidates before applying the more expensive cross-encoder reranking step.
DENSE_CANDIDATE_K = 10
BM25_CANDIDATE_K = 5
RERANK_CANDIDATE_K = 5

# Give dense retrieval more influence based on the initial retrieval experiments.
RRF_K = 10
DENSE_WEIGHT = 3.0
BM25_WEIGHT = 1.0


def answer_question(
    question: str,
    client: QdrantClient,
    collection_name: str,
    bm25_index: BM25Index,
    reranker: CrossEncoder,
    top_k: int = 3,
    embedding_model: str = EMBEDDING_MODEL,
    generation_model: str = GENERATION_MODEL,
) -> dict:
    """
    Run the complete hybrid RAG question-answering
    pipeline.

    Question
    → dense and BM25 retrieval
    → weighted RRF
    → cross-encoder reranking
    → grounded answer generation
    """
    total_start = perf_counter()

    cleaned_question = question.strip()

    if not cleaned_question:
        raise ValueError(
            "The question cannot be empty."
        )

    if top_k <= 0:
        raise ValueError(
            "top_k must be greater than zero."
        )

    if top_k > RERANK_CANDIDATE_K:
        raise ValueError(
            "top_k cannot be greater than "
            f"{RERANK_CANDIDATE_K}."
        )

    # Each variable stores cumulative elapsed time for one pipeline stage, in milliseconds.
    dense_retrieval_ms = 0.0
    bm25_and_fusion_ms = 0.0
    reranking_ms = 0.0
    llm_generation_ms = 0.0

    def dense_retriever(
        query: str,
        candidate_k: int,
    ) -> list[dict]:
        """
        Retrieve dense candidates while measuring
        embedding + Qdrant search latency.
        """
        nonlocal dense_retrieval_ms

        dense_start = perf_counter()

        try:
            return retrieve_chunks_from_qdrant(
                query=query,
                client=client,
                collection_name=collection_name,
                embedding_model=embedding_model,
                top_k=candidate_k,
            )

        finally:
            dense_retrieval_ms += (
                perf_counter() - dense_start
            ) * 1000

    retrieval_backend = (
        "qdrant_bm25_weighted_rrf_cross_encoder"
    )

    try:
        # Dense retrieval happens inside this function
        # through the callback defined above.
        dense_before_hybrid = dense_retrieval_ms
        hybrid_start = perf_counter()

        try:
            hybrid_candidates = (
                retrieve_chunks_hybrid(
                    query=cleaned_question,
                    dense_retriever=dense_retriever,
                    bm25_index=bm25_index,
                    top_k=RERANK_CANDIDATE_K,
                    dense_candidate_k=(
                        DENSE_CANDIDATE_K
                    ),
                    bm25_candidate_k=(
                        BM25_CANDIDATE_K
                    ),
                    rrf_k=RRF_K,
                    dense_weight=DENSE_WEIGHT,
                    bm25_weight=BM25_WEIGHT,
                )
            )

        finally:
            hybrid_total_ms = (
                perf_counter() - hybrid_start
            ) * 1000

            dense_inside_hybrid_ms = (
                dense_retrieval_ms
                - dense_before_hybrid
            )

            # Exclude dense retrieval time to avoid counting it twice.
            bm25_and_fusion_ms += max(
                hybrid_total_ms
                - dense_inside_hybrid_ms,
                0.0,
            )

        reranking_start = perf_counter()

        try:
            retrieved_chunks = rerank_chunks(
                query=cleaned_question,
                chunks=hybrid_candidates,
                reranker=reranker,
                top_k=top_k,
            )

        finally:
            reranking_ms += (
                perf_counter() - reranking_start
            ) * 1000

    # Fall back to dense retrieval if hybrid retrieval or reranking fails.
    except Exception:
        logger.exception(
            "Hybrid retrieval or reranking failed. "
            "Falling back to dense retrieval."
        )

        fallback_dense_start = perf_counter()

        try:
            retrieved_chunks = (
                retrieve_chunks_from_qdrant(
                    query=cleaned_question,
                    client=client,
                    collection_name=collection_name,
                    embedding_model=embedding_model,
                    top_k=top_k,
                )
            )

        finally:
            # Add the fallback search to the total
            # dense-retrieval time already recorded.
            dense_retrieval_ms += (
                perf_counter()
                - fallback_dense_start
            ) * 1000

        retrieval_backend = (
            "qdrant_dense_fallback"
        )

    generation_start = perf_counter()

    try:
        generated_result = (
            generate_grounded_answer(
                query=cleaned_question,
                retrieved_chunks=retrieved_chunks,
                model=generation_model,
            )
        )

    finally:
        llm_generation_ms = (
            perf_counter() - generation_start
        ) * 1000

    total_ms = (
        perf_counter() - total_start
    ) * 1000

    latency_ms = {
        "dense_retrieval": round(
            dense_retrieval_ms,
            2,
        ),
        "bm25_and_fusion": round(
            bm25_and_fusion_ms,
            2,
        ),
        "reranking": round(
            reranking_ms,
            2,
        ),
        "llm_generation": round(
            llm_generation_ms,
            2,
        ),
        "total": round(
            total_ms,
            2,
        ),
    }

    logger.info(
        (
            "RAG latency (ms) | backend=%s | "
            "dense=%.2f | bm25_and_fusion=%.2f | "
            "reranking=%.2f | generation=%.2f | "
            "total=%.2f"
        ),
        retrieval_backend,
        latency_ms["dense_retrieval"],
        latency_ms["bm25_and_fusion"],
        latency_ms["reranking"],
        latency_ms["llm_generation"],
        latency_ms["total"],
    )

    return {
        "question": cleaned_question,
        "answer": generated_result["answer"],
        "sources": generated_result["sources"],
        "retrieval_backend": retrieval_backend,
        "generation_model": generated_result[
            "model"
        ],
        "latency_ms": latency_ms,
    }

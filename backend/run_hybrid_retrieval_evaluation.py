import argparse
import os

from dotenv import load_dotenv

from app.rag.reranker import (
    RERANKER_MODEL,
    create_reranker,
    rerank_chunks,
)

from app.rag.bm25_retriever import (
    create_bm25_index,
    retrieve_chunks_with_bm25,
)
from app.rag.embeddings import (
    EMBEDDING_MODEL,
)
from app.rag.evaluator import (
    evaluate_retrieval,
    load_retrieval_cases,
)
from app.rag.hybrid_retriever import (
    retrieve_chunks_hybrid,
)
from app.rag.qdrant_retriever import (
    retrieve_chunks_from_qdrant,
)
from app.rag.qdrant_store import (
    create_qdrant_client,
)
from app.rag.vector_store import (
    load_vector_store,
)



RERANK_CANDIDATE_K = 5

FINAL_TOP_K = 3

DENSE_CANDIDATE_K = 10
BM25_CANDIDATE_K = 5

RRF_K = 10

DENSE_WEIGHT = 3.0
BM25_WEIGHT = 1.0


def print_summary(
    backend_name: str,
    evaluation: dict,
) -> None:
    """
    Print summary metrics for one retriever.
    """
    print("\n" + "=" * 80)
    print(
        f"SUMMARY: {backend_name}"
    )
    print("=" * 80)

    print(
        "Evaluation cases:",
        evaluation["total_cases"],
    )

    print(
        "Top K:",
        evaluation["top_k"],
    )

    print(
        "Hits:",
        evaluation["hit_count"],
    )

    print(
        "Hit rate:",
        f"{evaluation['hit_rate']:.2%}",
    )

    print(
        "Top-1 accuracy:",
        f"{evaluation['top_1_accuracy']:.2%}",
    )

    print(
        "Mean reciprocal rank:",
        f"{evaluation['mean_reciprocal_rank']:.4f}",
    )


def print_failures(
    backend_name: str,
    evaluation: dict,
) -> None:
    """
    Print cases where the expected chunk was not retrieved.
    """
    failures = [
        result
        for result in evaluation["case_results"]
        if not result["hit"]
    ]

    print("\n" + "=" * 80)
    print(
        f"FAILURES: {backend_name}"
    )
    print("=" * 80)

    if not failures:
        print("No failed retrieval cases.")
        return

    for result in failures:
        print("\nQuestion:")
        print(result["question"])

        print(
            "Expected chunk:",
            result["expected_chunk_id"],
        )

        print(
            "Retrieved chunks:",
            result["retrieved_chunk_ids"],
        )


def print_rank_changes(
    dense_evaluation: dict,
    bm25_evaluation: dict,
    hybrid_evaluation: dict,
) -> None:
    """
    Show cases where hybrid retrieval changed the expected
    chunk's rank relative to dense retrieval.
    """
    print("\n" + "=" * 80)
    print("DENSE VS BM25 VS HYBRID RANK CHANGES")
    print("=" * 80)

    change_count = 0

    result_groups = zip(
        dense_evaluation["case_results"],
        bm25_evaluation["case_results"],
        hybrid_evaluation["case_results"],
    )

    for (
        dense_result,
        bm25_result,
        hybrid_result,
    ) in result_groups:
        dense_rank = dense_result[
            "expected_rank"
        ]

        bm25_rank = bm25_result[
            "expected_rank"
        ]

        hybrid_rank = hybrid_result[
            "expected_rank"
        ]

        if dense_rank == hybrid_rank:
            continue

        change_count += 1

        print("\n" + "-" * 80)

        print(
            "Question:",
            dense_result["question"],
        )

        print(
            "Expected chunk:",
            dense_result[
                "expected_chunk_id"
            ],
        )

        print(
            "Dense rank:",
            dense_rank,
        )

        print(
            "BM25 rank:",
            bm25_rank,
        )

        print(
            "Hybrid rank:",
            hybrid_rank,
        )

        print(
            "Dense results:",
            dense_result[
                "retrieved_chunk_ids"
            ],
        )

        print(
            "BM25 results:",
            bm25_result[
                "retrieved_chunk_ids"
            ],
        )

        print(
            "Hybrid results:",
            hybrid_result[
                "retrieved_chunk_ids"
            ],
        )

    if change_count == 0:
        print(
            "Hybrid retrieval did not change any "
            "expected-chunk ranks."
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", default="evaluation/retrieval_cases.json", help="Path to your own evaluation JSON file")
    args = parser.parse_args()
    load_dotenv()
    vector_store_path = os.getenv("VECTOR_STORE_PATH", "data/vector_store.json")

    if not os.getenv("OPENAI_API_KEY"):
        raise EnvironmentError(
            "OPENAI_API_KEY was not found. "
            "Add it to the .env file."
        )

    qdrant_url = os.getenv(
        "QDRANT_URL",
        "http://localhost:6333",
    )

    collection_name = os.getenv(
        "QDRANT_COLLECTION",
        "enterprise_documents",
    )

    vector_store = load_vector_store(
        vector_store_path
    )

    if vector_store["embedding_model"] != EMBEDDING_MODEL:
        raise ValueError("Embedding model mismatch. Regenerate the artifact.")

    cases = load_retrieval_cases(
        args.cases
    )

    known_ids = {chunk["chunk_id"] for chunk in vector_store["chunks"]}
    if not cases or any(case["expected_chunk_id"] not in known_ids for case in cases):
        raise ValueError("Use non-empty evaluation cases with chunk IDs from your current vector store.")

    qdrant_client = create_qdrant_client(
        url=qdrant_url,
        api_key=os.getenv("QDRANT_API_KEY", "").strip() or None,
    )

    bm25_index = create_bm25_index(
        vector_store["chunks"]
    )

    reranker = create_reranker()

    def dense_retriever(
        query: str,
        top_k: int,
    ) -> list[dict]:
        return retrieve_chunks_from_qdrant(
            query=query,
            client=qdrant_client,
            collection_name=collection_name,
            embedding_model=EMBEDDING_MODEL,
            top_k=top_k,
        )

    def bm25_retriever(
        query: str,
        top_k: int,
    ) -> list[dict]:
        return retrieve_chunks_with_bm25(
            query=query,
            bm25_index=bm25_index,
            top_k=top_k,
        )

    def hybrid_retriever(
        query: str,
        top_k: int,
    ) -> list[dict]:
        return retrieve_chunks_hybrid(
            query=query,
            dense_retriever=dense_retriever,
            bm25_index=bm25_index,
            top_k=top_k,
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

    def reranked_hybrid_retriever(
        query: str,
        top_k: int,
        ) -> list[dict]:
        hybrid_candidates = (
        retrieve_chunks_hybrid(
            query=query,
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

        return rerank_chunks(
            query=query,
            chunks=hybrid_candidates,
            reranker=reranker,
            top_k=top_k,
        )

    print("Embedding model:", EMBEDDING_MODEL)
    print("Qdrant URL:", qdrant_url)
    print("Collection:", collection_name)

    print(
        "BM25 indexed chunks:",
        len(bm25_index["chunks"]),
    )

    print(
        "Dense candidate count:",
        DENSE_CANDIDATE_K,
    )

    print(
        "BM25 candidate count:",
        BM25_CANDIDATE_K,
    )

    print("RRF constant:", RRF_K)

    print(
        "Dense weight:",
        DENSE_WEIGHT,
    )

    print(
        "BM25 weight:",
        BM25_WEIGHT,
    )

    print(
        "Reranker model:",
        RERANKER_MODEL,
    )

    print(
        "Reranker candidate count:",
        RERANK_CANDIDATE_K,
    )

    print(
        "\nRunning dense retrieval evaluation..."
    )

    dense_evaluation = evaluate_retrieval(
        cases=cases,
        retriever=dense_retriever,
        top_k=FINAL_TOP_K,
    )

    print(
        "Running BM25 retrieval evaluation..."
    )

    bm25_evaluation = evaluate_retrieval(
        cases=cases,
        retriever=bm25_retriever,
        top_k=FINAL_TOP_K,
    )

    print(
        "Running hybrid retrieval evaluation..."
    )

    hybrid_evaluation = evaluate_retrieval(
        cases=cases,
        retriever=hybrid_retriever,
        top_k=FINAL_TOP_K,
    )

    print(
        "Running reranked hybrid evaluation..."
    )

    reranked_evaluation = evaluate_retrieval(
        cases=cases,
        retriever=reranked_hybrid_retriever,
        top_k=FINAL_TOP_K,
    )

    print_summary(
        backend_name="QDRANT DENSE",
        evaluation=dense_evaluation,
    )

    print_summary(
        backend_name="BM25",
        evaluation=bm25_evaluation,
    )

    print_summary(
        backend_name="HYBRID RRF",
        evaluation=hybrid_evaluation,
    )

    print_summary(
    backend_name="HYBRID + RERANKER",
    evaluation=reranked_evaluation,
    )

    print_failures(
        backend_name="QDRANT DENSE",
        evaluation=dense_evaluation,
    )

    print_failures(
        backend_name="BM25",
        evaluation=bm25_evaluation,
    )

    print_failures(
        backend_name="HYBRID RRF",
        evaluation=hybrid_evaluation,
    )

    print_failures(
    backend_name="HYBRID + RERANKER",
    evaluation=reranked_evaluation,
    )

    print_rank_changes(
        dense_evaluation=dense_evaluation,
        bm25_evaluation=bm25_evaluation,
        hybrid_evaluation=hybrid_evaluation,
    )


if __name__ == "__main__":
    main()

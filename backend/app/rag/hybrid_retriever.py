from collections.abc import Callable

from app.rag.bm25_retriever import (
    BM25Index,
    retrieve_chunks_with_bm25,
)


RetrieverFunction = Callable[
    [str, int],
    list[dict],
]


def reciprocal_rank_fusion(
    dense_results: list[dict],
    bm25_results: list[dict],
    top_k: int = 3,
    rrf_k: int = 10,
    dense_weight: float = 3.0,
    bm25_weight: float = 1.0,
) -> list[dict]:
    """
    Combine dense and BM25 rankings using weighted
    Reciprocal Rank Fusion.

    Dense retrieval receives more influence because it
    performs substantially better on the evaluation set.
    """
    if top_k <= 0:
        raise ValueError(
            "top_k must be greater than zero."
        )

    if rrf_k <= 0:
        raise ValueError(
            "rrf_k must be greater than zero."
        )

    if dense_weight <= 0:
        raise ValueError(
            "dense_weight must be greater than zero."
        )

    if bm25_weight <= 0:
        raise ValueError(
            "bm25_weight must be greater than zero."
        )

    # Merge results by chunk ID so the same chunk can benefit from both retrieval methods.
    fused_entries = {}

    rankings = [
        (
            "dense",
            dense_results,
            "similarity_score",
            dense_weight,
        ),
        (
            "bm25",
            bm25_results,
            "bm25_score",
            bm25_weight,
        ),
    ]

    for (
        source_name,
        ranked_chunks,
        source_score_field,
        source_weight,
    ) in rankings:
        for rank, chunk in enumerate(
            ranked_chunks,
            start=1,
        ):
            chunk_id = chunk["chunk_id"]

            if chunk_id not in fused_entries:
                base_chunk = {
                    key: value
                    for key, value in chunk.items()
                    if key
                    not in {
                        "similarity_score",
                        "bm25_score",
                        "rrf_score",
                    }
                }

                fused_entries[chunk_id] = {
                    "chunk": base_chunk,
                    "rrf_score": 0.0,
                    "source_ranks": {},
                    "source_scores": {},
                    "source_contributions": {},
                }

            entry = fused_entries[
                chunk_id
            ]

            # Use ranking positions instead of raw scores, since dense and BM25 scores are not directly comparable.
            contribution = (
                source_weight
                / (rrf_k + rank)
            )

            entry["rrf_score"] += (
                contribution
            )

            # Keep the original rankings and scores for retrieval diagnostics.
            entry["source_ranks"][
                source_name
            ] = rank

            entry["source_scores"][
                source_name
            ] = chunk.get(
                source_score_field
            )

            entry["source_contributions"][
                source_name
            ] = contribution

    fused_results = []

    for entry in fused_entries.values():
        result = dict(
            entry["chunk"]
        )

        result["rrf_score"] = (
            entry["rrf_score"]
        )

        result["dense_rank"] = (
            entry["source_ranks"].get(
                "dense"
            )
        )

        result["bm25_rank"] = (
            entry["source_ranks"].get(
                "bm25"
            )
        )

        result["dense_score"] = (
            entry["source_scores"].get(
                "dense"
            )
        )

        result["bm25_score"] = (
            entry["source_scores"].get(
                "bm25"
            )
        )

        result["dense_contribution"] = (
            entry[
                "source_contributions"
            ].get(
                "dense"
            )
        )

        result["bm25_contribution"] = (
            entry[
                "source_contributions"
            ].get(
                "bm25"
            )
        )

        result["retrieval_sources"] = sorted(
            entry["source_ranks"].keys()
        )

        fused_results.append(
            result
        )

    def fusion_sort_key(
        chunk: dict,
    ) -> tuple:
        available_ranks = [
            rank
            for rank in [
                chunk["dense_rank"],
                chunk["bm25_rank"],
            ]
            if rank is not None
        ]

        best_rank = min(
            available_ranks
        )

        source_count = len(
            chunk["retrieval_sources"]
        )

        return (
            -chunk["rrf_score"],
            -source_count,
            best_rank,
            chunk["chunk_id"],
        )

    fused_results.sort(
        key=fusion_sort_key
    )

    return fused_results[:top_k]


def retrieve_chunks_hybrid(
    query: str,
    dense_retriever: RetrieverFunction,
    bm25_index: BM25Index,
    top_k: int = 3,
    dense_candidate_k: int = 10,
    bm25_candidate_k: int = 5,
    rrf_k: int = 10,
    dense_weight: float = 3.0,
    bm25_weight: float = 1.0,
) -> list[dict]:
    """
    Retrieve dense and BM25 candidate lists, then combine
    them using Reciprocal Rank Fusion.
    """
    cleaned_query = query.strip()

    if not cleaned_query:
        raise ValueError(
            "The retrieval query cannot be empty."
        )

    if top_k <= 0:
        raise ValueError(
            "top_k must be greater than zero."
        )

    if dense_candidate_k < top_k:
        raise ValueError(
            "dense_candidate_k must be at least top_k."
        )

    if bm25_candidate_k < top_k:
        raise ValueError(
            "bm25_candidate_k must be at least top_k."
        )

    dense_results = dense_retriever(
        cleaned_query,
        dense_candidate_k,
    )

    bm25_results = retrieve_chunks_with_bm25(
        query=cleaned_query,
        bm25_index=bm25_index,
        top_k=bm25_candidate_k,
    )

    return reciprocal_rank_fusion(
    dense_results=dense_results,
    bm25_results=bm25_results,
    top_k=top_k,
    rrf_k=rrf_k,
    dense_weight=dense_weight,
    bm25_weight=bm25_weight,
)

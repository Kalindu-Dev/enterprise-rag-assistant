import pytest

from app.rag.hybrid_retriever import reciprocal_rank_fusion

def test_weighted_rrf_combines_dense_and_bm25_ranking():
    """
    A chunk found by both retrievers should receive
    contributions from both ranking and rise to the top.
    """

    dense_results = [
        {
            "chunk_id": "chunk_a",
            "text": "Dense result A",
            "similarity_score": 0.90,
        },
        {
            "chunk_id": "chunk_b",
            "text": "Dense result B",
            "similarity_score": 0.80,
        }
    ]

    bm25_results = [
        {
            "chunk_id": "chunk_b",
            "text": "BM25 result B",
            "bm25_score": 7.0,
        },
        {
            "chunk_id": "chunk_c",
            "text": "BM25 result C",
            "bm25_score": 5.0,
        },
    ]

    results = reciprocal_rank_fusion(
        dense_results=dense_results,
        bm25_results=bm25_results,
        top_k=3,
        rrf_k=10,
        dense_weight=3.0,
        bm25_weight=1.0,
    )

    assert [
        chunk["chunk_id"]
        for chunk in results
    ] == [
        "chunk_b",
        "chunk_a",
        "chunk_c",
    ]

    first_result = results[0]

    assert first_result["chunk_id"] == "chunk_b"
    assert first_result["dense_rank"] == 2
    assert first_result["bm25_rank"] == 1
    assert first_result["dense_score"] == 0.80
    assert first_result["bm25_score"] == 7.0

    assert first_result["retrieval_sources"] == [
        "bm25",
        "dense",
    ]

    expected_rrf_score = (
        3.0 / (10 + 2)
        + 1.0 / (10 + 1)
    )

    assert first_result["rrf_score"] == pytest.approx(
        expected_rrf_score
    )

import pytest

from app.rag import service


def make_generated_result(
    chunk_id: str,
) -> dict:
    """
    Create a small fake result resembling the output
    from generate_grounded_answer().
    """
    return {
        "answer": (
            "The fictional rover uses "
            "solar power. [Source 1]"
        ),
        "sources": [
            {
                "source_number": 1,
                "chunk_id": chunk_id,
                "document_name": "rover.md",
                "document_title": "Rover Notes",
                "section_title": "Power",
                "similarity_score": None,
                "reranker_score": 5.0,
                "rrf_score": 0.35,
                "dense_score": 0.70,
                "bm25_score": 12.0,
                "pre_rerank_rank": 1,
                "dense_rank": 1,
                "bm25_rank": 1,
                "retrieval_sources": [
                    "bm25",
                    "dense",
                ],
            },
        ],
        "model": "fake-generation-model",
    }


def test_answer_question_returns_complete_service_response(
    monkeypatch,
):
    """
    The normal hybrid path should return the expected
    response structure and backend name.
    """
    hybrid_candidates = [
        {
            "chunk_id": "rover_power",
            "document_name": "rover.md",
            "document_title": "Rover Notes",
            "section_title": "Power",
            "text": (
                "The fictional rover uses "
                "solar power."
            ),
            "rrf_score": 0.35,
        },
    ]

    reranked_chunks = [
        {
            **hybrid_candidates[0],
            "pre_rerank_rank": 1,
            "reranker_score": 5.0,
        },
    ]

    def fake_hybrid_retrieval(**kwargs):
        assert kwargs["query"] == (
            "How is the rover powered?"
        )

        return hybrid_candidates

    def fake_reranking(**kwargs):
        assert kwargs["chunks"] == hybrid_candidates
        assert kwargs["top_k"] == 3

        return reranked_chunks

    def fake_generation(**kwargs):
        assert kwargs["query"] == (
            "How is the rover powered?"
        )
        assert kwargs["retrieved_chunks"] == (
            reranked_chunks
        )

        return make_generated_result(
            "rover_power"
        )

    monkeypatch.setattr(
        service,
        "retrieve_chunks_hybrid",
        fake_hybrid_retrieval,
    )

    monkeypatch.setattr(
        service,
        "rerank_chunks",
        fake_reranking,
    )

    monkeypatch.setattr(
        service,
        "generate_grounded_answer",
        fake_generation,
    )

    result = service.answer_question(
        question="How is the rover powered?",
        client=object(),
        collection_name="test_collection",
        bm25_index={
            "model": None,
            "chunks": [],
        },
        reranker=object(),
        top_k=3,
        embedding_model="fake-embedding-model",
        generation_model="fake-generation-model",
    )

    assert result["question"] == (
        "How is the rover powered?"
    )

    assert result["answer"].startswith(
        "The fictional rover uses"
    )

    assert len(result["sources"]) == 1

    assert (
        result["sources"][0]["chunk_id"]
        == "rover_power"
    )

    assert result["retrieval_backend"] == (
        "qdrant_bm25_weighted_rrf_cross_encoder"
    )

    assert result["generation_model"] == (
        "fake-generation-model"
    )

    assert set(result["latency_ms"]) == {
        "dense_retrieval",
        "bm25_and_fusion",
        "reranking",
        "llm_generation",
        "total",
    }

    assert all(
        value >= 0
        for value in result["latency_ms"].values()
    )


def test_answer_question_uses_dense_fallback(
    monkeypatch,
):
    """
    If hybrid retrieval or reranking fails, the service
    should use dense retrieval and still generate an
    answer.
    """
    fallback_chunk = {
        "chunk_id": "dense_fallback_chunk",
        "document_name": "fallback-policy.md",
        "document_title": "Fallback Policy",
        "section_title": "Relevant Section",
        "text": "Fallback evidence.",
        "similarity_score": 0.75,
    }

    dense_call_details = {
        "call_count": 0,
    }

    def failing_hybrid_retrieval(**kwargs):
        raise RuntimeError(
            "Simulated hybrid retrieval failure."
        )

    def fake_dense_retrieval(
        query,
        client,
        collection_name,
        embedding_model,
        top_k,
    ):
        dense_call_details["call_count"] += 1
        dense_call_details["query"] = query
        dense_call_details["top_k"] = top_k

        return [
            fallback_chunk,
        ]

    def fake_generation(**kwargs):
        assert kwargs["retrieved_chunks"] == [
            fallback_chunk,
        ]

        return make_generated_result(
            "dense_fallback_chunk"
        )

    monkeypatch.setattr(
        service,
        "retrieve_chunks_hybrid",
        failing_hybrid_retrieval,
    )

    monkeypatch.setattr(
        service,
        "retrieve_chunks_from_qdrant",
        fake_dense_retrieval,
    )

    monkeypatch.setattr(
        service,
        "generate_grounded_answer",
        fake_generation,
    )

    result = service.answer_question(
        question="Use the fallback path.",
        client=object(),
        collection_name="test_collection",
        bm25_index={
            "model": None,
            "chunks": [],
        },
        reranker=object(),
        top_k=3,
        embedding_model="fake-embedding-model",
        generation_model="fake-generation-model",
    )

    assert dense_call_details["call_count"] == 1
    assert dense_call_details["query"] == (
        "Use the fallback path."
    )
    assert dense_call_details["top_k"] == 3

    assert result["retrieval_backend"] == (
        "qdrant_dense_fallback"
    )

    assert (
        result["sources"][0]["chunk_id"]
        == "dense_fallback_chunk"
    )

    assert "latency_ms" in result


def test_answer_question_rejects_empty_question():
    """
    Blank questions should fail before retrieval or
    generation begins.
    """
    with pytest.raises(
        ValueError,
        match="cannot be empty",
    ):
        service.answer_question(
            question="   ",
            client=object(),
            collection_name="test_collection",
            bm25_index={
                "model": None,
                "chunks": [],
            },
            reranker=object(),
        )

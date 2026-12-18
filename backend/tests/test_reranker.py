import pytest

from app.rag.reranker import rerank_chunks


class FakeReranker:
    """
    Small deterministic replacement for the real
    cross-encoder.
    """

    def __init__(self):
        self.received_pairs = None

    def predict(self, query_chunk_pairs):
        self.received_pairs = query_chunk_pairs

        return [
            0.2,
            4.7,
            -1.3,
        ]


def test_reranker_orders_chunks_by_cross_encoder_score():
    """
    Reranking should sort chunks from the highest
    cross-encoder score to the lowest.
    """
    chunks = [
        {
            "chunk_id": "chunk_a",
            "document_title": "Policy A",
            "document_name": "policy-a.md",
            "section_title": "Section A",
            "text": "First passage.",
            "rrf_score": 0.40,
        },
        {
            "chunk_id": "chunk_b",
            "document_title": "Policy B",
            "document_name": "policy-b.md",
            "section_title": "Section B",
            "text": "Second passage.",
            "rrf_score": 0.30,
        },
        {
            "chunk_id": "chunk_c",
            "document_title": "Policy C",
            "document_name": "policy-c.md",
            "section_title": "Section C",
            "text": "Third passage.",
            "rrf_score": 0.20,
        },
    ]

    fake_reranker = FakeReranker()

    results = rerank_chunks(
        query="Which passage is most relevant?",
        chunks=chunks,
        reranker=fake_reranker,
        top_k=3,
    )

    assert [
        chunk["chunk_id"]
        for chunk in results
    ] == [
        "chunk_b",
        "chunk_a",
        "chunk_c",
    ]

    assert results[0]["reranker_score"] == pytest.approx(
        4.7
    )
    assert results[1]["reranker_score"] == pytest.approx(
        0.2
    )
    assert results[2]["reranker_score"] == pytest.approx(
        -1.3
    )

    # The original order is retained as diagnostic
    # metadata even after sorting.
    assert results[0]["pre_rerank_rank"] == 2
    assert results[1]["pre_rerank_rank"] == 1
    assert results[2]["pre_rerank_rank"] == 3

    assert len(fake_reranker.received_pairs) == 3

    assert fake_reranker.received_pairs[0][0] == (
        "Which passage is most relevant?"
    )

    assert (
        "First passage."
        in fake_reranker.received_pairs[0][1]
    )

from app.rag.bm25_retriever import (
    create_bm25_index,
    retrieve_chunks_with_bm25
)

def test_bm25_ranks_exact_keyword_match_first():
    """
    BM25 should rank the chunk containing the query's
    important exact terms above unrelated chunks.
    """

    chunks = [
        {"chunk_id": "garden_orchids", "document_name": "garden.md",
         "document_title": "Garden Notes", "section_title": "Orchids",
         "text": "Orchids thrive in indirect sunlight and humid air."},
        {"chunk_id": "music_piano", "document_name": "music.md",
         "document_title": "Music Notes", "section_title": "Piano",
         "text": "A piano has keys and strings."},
        {"chunk_id": "space_mars", "document_name": "space.md",
         "document_title": "Space Notes", "section_title": "Mars",
         "text": "Mars is a rocky planet with two moons."},
    ]

    bm25_index = create_bm25_index(chunks)

    results = retrieve_chunks_with_bm25(
        query=("orchids sunlight"),
        bm25_index=bm25_index,
        top_k=3,

    )

    assert results
    assert(
        results[0]["chunk_id"] == "garden_orchids"
    )
    assert results[0]["bm25_score"] > 0

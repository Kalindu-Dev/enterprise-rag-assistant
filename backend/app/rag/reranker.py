from sentence_transformers import CrossEncoder

RERANKER_MODEL = ("cross-encoder/ms-marco-MiniLM-L6-v2")

def create_reranker(
        model_name: str = RERANKER_MODEL
) -> CrossEncoder:
    """
    Loads the cross-reranking model.

    This should be called once when the application or
    evaluation script starts, not once per query.
    """

    return CrossEncoder(model_name)

def build_reranker_text(chunk: dict) -> str:
    """
    Combines useful chunk fields into the passage that
    will be scored by the reranker.
    """

    fields = [
        chunk.get("document_title",""),
        chunk.get("document_name",""),
        chunk.get("section_title",""),
        chunk.get("text","")
    ]

    return "\n".join(
        str(field)
        for field in fields
        if field
    )

def rerank_chunks(
        query: str,
        chunks: list[dict],
        reranker: CrossEncoder,
        top_k: int = 3
) -> list[dict]:
    """
    Scores query-chunk pairs with a cross-encoder and
    returns the highest scoring chunks.
    """

    cleaned_query = query.strip()

    if not cleaned_query:
        raise ValueError(
            "The reranking query cannot be empty."
        )

    if top_k <= 0:
        raise ValueError(
            "top_k must be greater than zero."
        )

    if not chunks:
        return []

    query_chunk_pairs = [
        (
            cleaned_query,
            build_reranker_text(chunk),
        )
        for chunk in chunks
    ]

    scores = reranker.predict(query_chunk_pairs)

    reranked_chunks = []

    for original_rank, (
        chunk,
        score,
    ) in enumerate(
        zip(chunks, scores),
        start=1,
    ):
        reranked_chunk = dict(
            chunk
        )

        reranked_chunk[
            "pre_rerank_rank"
        ] = original_rank

        reranked_chunk[
            "reranker_score"
        ] = float(score)

        reranked_chunks.append(
            reranked_chunk
        )

    reranked_chunks.sort(
        key=lambda chunk: (
            -chunk["reranker_score"],
            chunk["pre_rerank_rank"],
            chunk["chunk_id"],
        )
    )

    return reranked_chunks[:top_k]

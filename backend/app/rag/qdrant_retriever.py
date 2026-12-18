from qdrant_client import QdrantClient
from app.rag.embeddings import create_embeddings

def retrieve_chunks_from_qdrant(
        query: str,
        client: QdrantClient,
        collection_name: str,
        embedding_model: str,
        top_k: int = 3
) -> list[dict]:
    """
    Retrieve the chunks that are most semantically similar to the
    user's query using Qdrant.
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

    query_embedding = create_embeddings(
        texts=[cleaned_query],
        model=embedding_model
    )[0]

    query_response = client.query_points(
        collection_name=collection_name,
        query=query_embedding,
        limit=top_k,
        with_payload=True,
        with_vectors=False
    )

    retrieved_chunks = []

    for point in query_response.points:
        if point.payload is None:
            raise ValueError(f"Qdrant point {point.id} has no payload.")

        retrieved_chunk = dict(point.payload)

        retrieved_chunk["similarity_score"] = (point.score)

        retrieved_chunks.append(retrieved_chunk)

    return retrieved_chunks

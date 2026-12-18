from uuid import NAMESPACE_URL, uuid5
from qdrant_client import QdrantClient, models

def create_qdrant_client(
        url: str,
        api_key: str | None = None,
        ) -> QdrantClient:
    """
    Create a client for either local Qdrant or
    Qdrant Cloud.

    Local Qdrant normally requires only a URL.
    Qdrant Cloud also requires a database API key.
    """

    return QdrantClient(
        url=url,
        api_key=api_key,
        )

def reset_collection(
        client: QdrantClient,
        collection_name: str,
        vector_size: int,
        replace: bool = False,
) -> None:
    """
    Creates a collection; deletes an existing collection only if replace=True.
    """

    if vector_size <= 0:
        raise ValueError("The vector size must be greater than zero.")

    if client.collection_exists(collection_name):
        if not replace:
            raise ValueError("Collection already exists. Choose another QDRANT_COLLECTION or rerun with --replace to delete and rebuild it.")
        client.delete_collection(collection_name=collection_name)

    client.create_collection(
        collection_name=collection_name,
        vectors_config=models.VectorParams(
            size=vector_size,
            distance=models.Distance.COSINE
        )
    )

    client.create_payload_index(
        collection_name=collection_name,
        field_name="document_name",
        field_schema=models.PayloadSchemaType.KEYWORD
    )

def create_point(embedded_chunk: dict) -> models.PointStruct:
    """
    Converts one embedded chunk into a Qdrant point.
    """

    chunk_id = embedded_chunk["chunk_id"]

    point_id = str(
        uuid5(
            NAMESPACE_URL,
            chunk_id
        )
    )

    payload = {
        key: value
        for key, value in embedded_chunk.items()
        if key != "embedding"
    }

    return models.PointStruct(
        id=point_id,
        vector=embedded_chunk["embedding"],
        payload=payload
    )

def upload_embedded_chunks(
        client: QdrantClient,
        collection_name: str,
        embedded_chunks: list[dict],
        batch_size: int = 64
) -> int:
    """
    Converts embedded chunks into points and upload them to Qdrant in batches.
    """

    if batch_size <= 0:
        raise ValueError(
            "The batch size must be greater than zero."
        )

    points = [
        create_point(chunk)
        for chunk in embedded_chunks
    ]

    for start_index in range(
        0,
        len(points),
        batch_size,
    ):
        batch = points[
            start_index:start_index + batch_size
        ]

        client.upsert(
            collection_name=collection_name,
            points=batch,
            wait=True,
        )

    return len(points)

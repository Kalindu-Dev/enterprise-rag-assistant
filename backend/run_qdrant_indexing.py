import argparse
import os

from dotenv import load_dotenv

from app.rag.qdrant_store import (
    create_qdrant_client,
    reset_collection,
    upload_embedded_chunks,
)
from app.rag.vector_store import load_vector_store
from app.rag.embeddings import EMBEDDING_MODEL




def main() -> None:
    parser = argparse.ArgumentParser(description="Populate Qdrant from the local vector artifact.")
    parser.add_argument("--replace", action="store_true", help="Delete and rebuild the configured collection if it exists.")
    args = parser.parse_args()
    load_dotenv()
    vector_store_path = os.getenv("VECTOR_STORE_PATH", "data/vector_store.json")

    qdrant_url = os.getenv(
        "QDRANT_URL",
        "http://localhost:6333",
    )

    QDRANT_API_KEY = (
        os.getenv("QDRANT_API_KEY", "").strip()
        or None
    )

    collection_name = os.getenv(
        "QDRANT_COLLECTION",
        "enterprise_documents",
    )

    vector_store = load_vector_store(
        vector_store_path
    )

    if vector_store["embedding_model"] != EMBEDDING_MODEL:
        raise ValueError("Embedding model mismatch. Regenerate the artifact using run_indexing.py.")

    embedded_chunks = vector_store["chunks"]
    vector_size = vector_store["embedding_dimension"]

    if not embedded_chunks:
        raise ValueError(
            "The JSON vector store contains no chunks."
        )

    print("Connecting to Qdrant:", qdrant_url)
    print("Collection:", collection_name)
    print("Embedding model:", vector_store["embedding_model"])
    print("Vector dimension:", vector_size)
    print("Chunks to upload:", len(embedded_chunks))

    client = create_qdrant_client(
        url=qdrant_url,
        api_key=QDRANT_API_KEY,
    )

    print("\nCreating collection...")

    reset_collection(
        client=client,
        collection_name=collection_name,
        vector_size=vector_size,
        replace=args.replace,
    )

    print("Uploading points...")

    uploaded_count = upload_embedded_chunks(
        client=client,
        collection_name=collection_name,
        embedded_chunks=embedded_chunks,
    )

    print("\nQdrant indexing completed.")
    print("Uploaded points:", uploaded_count)


if __name__ == "__main__":
    main()

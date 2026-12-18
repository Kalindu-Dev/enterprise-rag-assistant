import os

from dotenv import load_dotenv

from app.rag.chunker import chunk_documents
from app.rag.document_loader import load_documents
from app.rag.embeddings import EMBEDDING_MODEL, embed_chunks
from app.rag.vector_store import save_vector_store


KNOWLEDGE_BASE_DIR = "knowledge_base"


def main() -> None:
    load_dotenv()
    vector_store_path = os.getenv("VECTOR_STORE_PATH", "data/vector_store.json")

    if not os.getenv("OPENAI_API_KEY"):
        raise EnvironmentError(
            "OPENAI_API_KEY was not found. "
            "Add it to your .env file."
        )

    documents = load_documents(
        KNOWLEDGE_BASE_DIR
    )

    print(f"Loaded documents: {len(documents)}")

    chunks = chunk_documents(documents)

    if not chunks:
        raise ValueError("No chunks created. Add non-empty supported documents to knowledge_base/.")
    if len({chunk["chunk_id"] for chunk in chunks}) != len(chunks):
        raise ValueError("Duplicate chunk IDs. Use distinct filenames and section headings before indexing.")

    print(f"Created chunks: {len(chunks)}")
    print(f"Embedding model: {EMBEDDING_MODEL}")
    print("Creating embeddings...")

    embedded_chunks = embed_chunks(
        chunks=chunks,
        model=EMBEDDING_MODEL,
    )

    if len(embedded_chunks) != len(chunks):
        raise ValueError("Embedding count does not match the chunk count.")

    print(f"Created embeddings: {len(embedded_chunks)}")

    if embedded_chunks:
        embedding_dimension = len(
            embedded_chunks[0]["embedding"]
        )

        print(
            f"Embedding dimension: {embedding_dimension}"
        )

    saved_path = save_vector_store(
        embedded_chunks=embedded_chunks,
        output_path=vector_store_path,
        embedding_model=EMBEDDING_MODEL,
    )

    print(f"Vector store saved to: {saved_path}")

if __name__ == "__main__":
    main()

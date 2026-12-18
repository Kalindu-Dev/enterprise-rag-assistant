import json
import math
from pathlib import Path

def save_vector_store(
        embedded_chunks: list[dict],
        output_path: str,
        embedding_model: str
) -> Path:
    """
    Save embedded chunks and index metadata to a local JSON file.
    """

    vector_store_path = Path(output_path)

    vector_store_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    embedding_dimension = 0

    if embedded_chunks:
        embedding_dimension = len(
            embedded_chunks[0]["embedding"]
        )

    vector_store_data = {
        "embedding_model": embedding_model,
        "embedding_dimension": embedding_dimension,
        "chunk_count": len(embedded_chunks),
        "chunks": embedded_chunks,
    }

    vector_store_path.write_text(
        json.dumps(
            vector_store_data,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    return vector_store_path

def load_vector_store(vector_store_path: str) -> dict:
    """
    Load a previously generated local vector store.
    """

    path = Path(vector_store_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Vector store not found: {vector_store_path}. Add documents and run python run_indexing.py from backend/."
        )

    if not path.is_file():
        raise ValueError(
            f"Expected a vector-store file, got: {vector_store_path}"
        )

    vector_store_data = json.loads(
        path.read_text(encoding="utf-8")
    )

    required_fields = {
        "embedding_model",
        "embedding_dimension",
        "chunk_count",
        "chunks",
    }

    missing_fields = required_fields - vector_store_data.keys()

    if missing_fields:
        raise ValueError(
            "Vector store is missing required fields: "
            f"{sorted(missing_fields)}"
        )

    chunks = vector_store_data["chunks"]
    dimension = vector_store_data["embedding_dimension"]
    if not isinstance(chunks, list) or not chunks:
        raise ValueError("Vector store has no chunks. Run python run_indexing.py.")
    if not isinstance(dimension, int) or dimension <= 0 or vector_store_data["chunk_count"] != len(chunks):
        raise ValueError("Invalid vector-store count or dimension. Regenerate the artifact.")
    ids = set()
    for chunk in chunks:
        required = {"chunk_id", "text", "document_name", "document_title", "section_title", "embedding"}
        if not isinstance(chunk, dict) or not required.issubset(chunk):
            raise ValueError("A vector-store chunk is missing required fields.")
        if any(not isinstance(chunk[field], str) or not chunk[field].strip()
               for field in required - {"embedding"}):
            raise ValueError("Vector-store chunk metadata and text must be non-empty strings.")
        if chunk["chunk_id"] in ids:
            raise ValueError("Duplicate chunk ID in vector store. Regenerate the artifact.")
        ids.add(chunk["chunk_id"])
        if not isinstance(chunk["embedding"], list) or len(chunk["embedding"]) != dimension:
            raise ValueError("Inconsistent embedding dimensions. Regenerate the artifact.")
        if any(type(value) not in (int, float) or not math.isfinite(value)
               for value in chunk["embedding"]):
            raise ValueError("Invalid embedding value. Regenerate the artifact.")
    return vector_store_data

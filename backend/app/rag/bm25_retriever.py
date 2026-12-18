import re
from typing import Any
from rank_bm25 import BM25Okapi

TERM_PATTERN = re.compile(r"[a-z0-9]+")

BM25Index = dict[str, Any]

def tokenize_for_bm25(text: str) -> list[str]:
    """
    Convert text into normalized terms for BM25.

    Example:
    "Orchids prefer indirect sunlight."
    →
    ["orchids", "prefer", "indirect", "sunlight"]
    """

    return TERM_PATTERN.findall(text.lower())

def build_bm25_search_text(chunk: dict) -> str:
    """
    Build the text BM25 will index for one chunk.

    We include document metadata so exact document names
    and titles can help distinguish similar policies.
    """

    searchable_fields = [
        chunk.get("document_title", ""),
        chunk.get("document_name", ""),
        chunk.get("text", "")
    ]

    return "\n".join(
        str(field)
        for field in searchable_fields
        if field
    )

def create_bm25_index(chunks: list[dict]) -> BM25Index:
    """
    Build an in-memory BM25 index from the existing chunks.
    """

    if not chunks:
        return {
            "model": None,
            "chunks": [],
        }

    indexed_chunks = []
    tokenized_corpus = []

    for chunk in chunks:
        chunk_id = chunk.get("chunk_id")

        if not chunk_id:
            raise ValueError(
                "Every BM25 chunk must have a chunk_id."
            )

        searchable_text = build_bm25_search_text(
            chunk
        )

        terms = tokenize_for_bm25(
            searchable_text
        )

        if not terms:
            raise ValueError(
                "No searchable terms were found for "
                f"chunk: {chunk_id}"
            )

        chunk_without_embedding = {
            key: value
            for key, value in chunk.items()
            if key != "embedding"
        }

        indexed_chunks.append(
            chunk_without_embedding
        )

        tokenized_corpus.append(
            terms
        )

    model = BM25Okapi(
        tokenized_corpus
    )

    return {
        "model": model,
        "chunks": indexed_chunks,
    }

def retrieve_chunks_with_bm25(
    query: str,
    bm25_index: BM25Index,
    top_k: int = 3,
) -> list[dict]:
    """
    Retrieve chunks using BM25 keyword scoring.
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

    model = bm25_index["model"]
    chunks = bm25_index["chunks"]

    if model is None or not chunks:
        return []

    query_terms = tokenize_for_bm25(
        cleaned_query
    )

    if not query_terms:
        return []

    scores = model.get_scores(
        query_terms
    )

    scored_chunk_indexes = []

    for chunk_index, score in enumerate(
        scores
    ):
        numeric_score = float(score)

        # A zero score means none of the query terms
        # contributed to this chunk.
        if abs(numeric_score) <= 1e-12:
            continue

        scored_chunk_indexes.append(
            (
                chunk_index,
                numeric_score,
            )
        )

    scored_chunk_indexes.sort(
        key=lambda item: (
            -item[1],
            chunks[item[0]]["chunk_id"],
        )
    )

    retrieved_chunks = []

    for chunk_index, score in (
        scored_chunk_indexes[:top_k]
    ):
        retrieved_chunk = dict(
            chunks[chunk_index]
        )

        retrieved_chunk["bm25_score"] = score

        retrieved_chunks.append(
            retrieved_chunk
        )

    return retrieved_chunks

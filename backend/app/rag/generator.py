import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
GENERATION_MODEL = os.getenv("OPENAI_GENERATION_MODEL", "gpt-5.4-nano")

INSUFFICIENT_CONTEXT_MESSAGE = (
    "I could not find enough information "
    "in the provided documents."
)

GROUNDING_INSTRUCTIONS = f"""
You are an enterprise document question-answering assistant.

Answer the user's question using only the retrieved context provided to you.

Rules:
1. Do not use outside knowledge.
2. Do not make assumptions beyond what the context states.
3. Cite supporting information using labels such as [Source 1].
4. If the context does not contain enough information to answer, clearly say:
   "{INSUFFICIENT_CONTEXT_MESSAGE}"
5. Keep the answer clear and concise.
""".strip()

def build_context(retrived_chunks: list[dict]) -> str:
    """
    Convert retrived chunk dictionaries into a
    numbered context string for the language model.
    """

    context_blocks = []

    for source_number, chunk in enumerate(
        retrived_chunks,
        start=1,
    ):
        context_block = (
            f"[Source {source_number}]\n"
            f"Document: {chunk['document_title']}\n"
            f"File: {chunk['document_name']}\n"
            f"Section: {chunk['section_title']}\n"
            f"Content:\n{chunk['text']}"
        )

        context_blocks.append(context_block)

    return "\n\n---\n\n".join(context_blocks)

def build_sources(
    retrieved_chunks: list[dict],
) -> list[dict]:
    """
    Create source records from retrieved chunks.

    Different retrieval backends may provide different
    score and ranking fields.
    """
    sources = []

    score_fields = [
        "similarity_score",
        "reranker_score",
        "rrf_score",
        "dense_score",
        "bm25_score",
    ]

    rank_fields = [
        "pre_rerank_rank",
        "dense_rank",
        "bm25_rank",
    ]

    for source_number, chunk in enumerate(
        retrieved_chunks,
        start=1,
    ):
        source = {
            "source_number": source_number,
            "chunk_id": chunk["chunk_id"],
            "document_name": chunk[
                "document_name"
            ],
            "document_title": chunk[
                "document_title"
            ],
            "section_title": chunk[
                "section_title"
            ],
        }

        for field_name in score_fields:
            value = chunk.get(field_name)

            if value is not None:
                source[field_name] = round(
                    float(value),
                    4,
                )

        for field_name in rank_fields:
            value = chunk.get(field_name)

            if value is not None:
                source[field_name] = int(
                    value
                )

        retrieval_sources = chunk.get(
            "retrieval_sources"
        )

        if retrieval_sources:
            source["retrieval_sources"] = list(
                retrieval_sources
            )

        sources.append(source)

    return sources

def generate_grounded_answer(
    query: str,
    retrieved_chunks: list[dict],
    model: str = GENERATION_MODEL,
) -> dict:
    """
    Generate an answer grounded in the retrieved chunks and
    return the answer together with its source metadata.
    """

    cleaned_query = query.strip()

    if not cleaned_query:
        raise ValueError("The question cannot be empty.")

    if not retrieved_chunks:
        return {
        "answer": INSUFFICIENT_CONTEXT_MESSAGE,
        "sources": [],
        "model": model,
    }

    context = build_context(retrieved_chunks)

    generation_input = (
        f"User question:\n"
        f"{cleaned_query}\n\n"
        f"Retrieved context:\n"
        f"<context>\n"
        f"{context}\n"
        f"</context>"
    )

    client = OpenAI()

    response = client.responses.create(
        model=model,
        instructions=GROUNDING_INSTRUCTIONS,
        input=generation_input,
    )

    answer = response.output_text.strip()

    if not answer:
        raise RuntimeError(
            "The generation model returned an empty answer."
        )

    return {
        "answer": answer,
        "sources": build_sources(retrieved_chunks),
        "model": model,
    }

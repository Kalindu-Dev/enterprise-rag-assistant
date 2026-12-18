from openai import OpenAI

EMBEDDING_MODEL = "text-embedding-3-small"

def create_embeddings(
        texts: list[str],
        model: str = EMBEDDING_MODEL
) -> list[list[float]]:
    """
    Converts a list of text strings into embedding vectors.

    The returned embeddings appear in the same order as the input texts.
    """

    if not texts:
        return []

    cleaned_texts = []

    for text in texts:
        cleaned_text = text.strip()

        if not cleaned_text:
            raise ValueError("Cannot create an embedding for empty text.")

        cleaned_texts.append(cleaned_text)

    client = OpenAI()

    response = client.embeddings.create(
        model=model,
        input=cleaned_texts
    )

    # Each returned embeddings has an index identifying which input it belongs to.
    ordered_embedding_items = sorted(
        response.data,
        key=lambda item: item.index,
    )

    embeddings = [
        item.embedding
        for item in ordered_embedding_items
    ]

    if len(embeddings) != len(cleaned_texts):
        raise RuntimeError(
            "The number of returned embeddings does not match the number of input texts."
        )

    return embeddings

def embed_chunks(
        chunks: list[dict],
        model: str = EMBEDDING_MODEL,
) -> list[dict]:
    """
    Creates an embedding for every chunk and attach it to a copy of the chunk dictionary.
    """

    if not chunks:
        return []

    chunk_texts = [
        chunk["text"]
        for chunk in chunks
    ]

    embeddings = create_embeddings(
        texts=chunk_texts,
        model=model
    )

    embedded_chunks = []

    for chunk, embedding in zip(chunks, embeddings):
        embedded_chunk = {
            **chunk,
            "embedding":embedding
        }

        embedded_chunks.append(embedded_chunk)

    return embedded_chunks

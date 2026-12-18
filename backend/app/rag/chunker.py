import re
from pathlib import Path


def create_slug(text: str) -> str:
    """
    Convert a title into a simple ID-friendly slug.

    Example:
    "Solar Power" -> "solar_power"
    """

    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = text.strip("_")
    return text


def chunk_markdown_by_headings(document: dict) -> list[dict]:
    """
    Split a Markdown document into chunks based on level-2 headings.

    Each '## Heading' section becomes one chunk.
    """

    document_name = document["document_name"]
    text = document["text"]

    # Split whenever we see a level-2 Markdown heading.
    # The parentheses keep the heading text in the result.
    parts = re.split(r"(^## .*$)", text, flags=re.MULTILINE)

    chunks = []

    # Capture document title if available.
    title_match = re.search(r"^# (.+)$", text, flags=re.MULTILINE)
    document_title = title_match.group(1).strip() if title_match else Path(document_name).stem

    # Plain Markdown without level-2 headings is one section.
    # Keep the existing heading-based behavior for sectioned documents.
    if len(parts) == 1:
        body = text.strip()
        if not body:
            return []
        return [{
            "chunk_id": f"{create_slug(Path(document_name).stem)}_document_content",
            "document_name": document_name,
            "document_title": document_title,
            "section_title": "Document Content",
            "text": body,
        }]

    # parts structure looks like:
    # [intro_text, heading_1, body_1, heading_2, body_2, ...]
    for index in range(1, len(parts), 2):
        heading = parts[index].strip()
        body = parts[index + 1].strip() if index + 1 < len(parts) else ""

        section_title = heading.replace("##", "").strip()

        if not body:
            continue

        document_slug = create_slug(Path(document_name).stem)
        section_slug = create_slug(section_title)

        chunk_id = f"{document_slug}_{section_slug}"

        chunk_text = f"{section_title}\n\n{body}"

        chunks.append(
            {
                "chunk_id": chunk_id,
                "document_name": document_name,
                "document_title": document_title,
                "section_title": section_title,
                "text": chunk_text,
            }
        )

    return chunks


def chunk_documents(documents: list[dict]) -> list[dict]:
    """
    Chunk multiple Markdown documents.
    """

    all_chunks = []

    for document in documents:
        document_chunks = chunk_markdown_by_headings(document)
        all_chunks.extend(document_chunks)

    return all_chunks

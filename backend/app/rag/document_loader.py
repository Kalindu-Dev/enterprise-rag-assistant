from pathlib import Path

from docx import Document
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {
    ".md": "markdown",
    ".pdf": "pdf",
    ".docx": "docx"
}

def create_default_title(file_path: Path) -> str:
    """
    Creates a readable title from the file name.

    Example:
    garden_notes.pdf
    → Garden Notes
    """

    return file_path.stem.replace(
        "_",
        " ",
    ).replace(
        "-",
        " ",
    ).title()

def load_markdown_as_text(
        file_path: Path
) -> str:
    """
    Read an existing Markdown file without changing it.
    """

    return file_path.read_text(encoding="utf-8")

def load_pdf_as_markdown(file_path: Path) -> str:
    """
    Extract text from a PDF and convert each page into
    a Markdown-style section.
    """

    reader = PdfReader(str(file_path))

    document_title = create_default_title(file_path)

    if reader.metadata:
        metadata_title = reader.metadata.title

        if metadata_title:
            document_title = str(
                metadata_title
            ).strip()

    page_sections = []

    for page_number, page in enumerate(reader.pages, start=1):
        page_text = (page.extract_text() or "").strip()

        if not page_text:
            continue

        page_sections.append(
            f"## Page {page_number}\n\n"
            f"{page_text}"
        )

    if not page_sections:
        raise ValueError(
            f"No text could be extracted from PDF: "
            f"{file_path.name}"
        )

    return (
        f"# {document_title}\n\n"
        + "\n\n".join(page_sections)
    )

def load_docx_as_markdown(
    file_path: Path,
) -> str:
    """
    Extract paragraphs from a DOCX document and convert
    its headings into Markdown-style headings.
    """
    document = Document(
        str(file_path)
    )

    document_title = create_default_title(
        file_path
    )

    title_found = False
    section_started = False
    markdown_blocks = []

    for paragraph in document.paragraphs:
        paragraph_text = (
            paragraph.text.strip()
        )

        if not paragraph_text:
            continue

        style_name = (
            paragraph.style.name
            if paragraph.style
            else ""
        )

        if (
            style_name == "Title"
            and not title_found
        ):
            document_title = paragraph_text
            title_found = True
            continue

        if style_name.startswith("Heading"):
            if (
                style_name == "Heading 1"
                and not title_found
            ):
                document_title = paragraph_text
                title_found = True
                continue

            markdown_blocks.append(
                f"## {paragraph_text}"
            )

            section_started = True
            continue

        if not section_started:
            markdown_blocks.append(
                "## Document Content"
            )

            section_started = True

        markdown_blocks.append(
            paragraph_text
        )

    if not markdown_blocks:
        raise ValueError(
            f"No text could be extracted from DOCX: "
            f"{file_path.name}"
        )

    return (
        f"# {document_title}\n\n"
        + "\n\n".join(markdown_blocks)
    )

def load_document_text(file_path: Path) -> str:
    """
    Select the correct loader based on the file extension.
    """

    extension = file_path.suffix.lower()

    if extension == ".md":
        return load_markdown_as_text(
            file_path
        )

    if extension == ".pdf":
        return load_pdf_as_markdown(
            file_path
        )

    if extension == ".docx":
        return load_docx_as_markdown(
            file_path
        )

    raise ValueError(
        f"Unsupported document type: {extension}"
    )

def load_documents(
    knowledge_base_dir: str,
) -> list[dict]:
    """
    Load every supported document from the knowledge-base
    folder into one common document structure.
    """
    knowledge_base_path = Path(
        knowledge_base_dir
    )

    if not knowledge_base_path.exists():
        raise FileNotFoundError(
            "Knowledge base folder not found: "
            f"{knowledge_base_dir}"
        )

    if not knowledge_base_path.is_dir():
        raise NotADirectoryError(
            "Expected a folder, got: "
            f"{knowledge_base_dir}"
        )

    documents = []

    file_paths = sorted(
        knowledge_base_path.iterdir(),
        key=lambda path: path.name.lower(),
    )

    for file_path in file_paths:
        if not file_path.is_file():
            continue

        extension = file_path.suffix.lower()

        if extension not in SUPPORTED_EXTENSIONS:
            continue

        text = load_document_text(
            file_path
        )

        documents.append(
            {
                "document_name": file_path.name,
                "document_path": str(file_path),
                "document_type": (
                    SUPPORTED_EXTENSIONS[
                        extension
                    ]
                ),
                "text": text,
            }
        )

    if not documents:
        raise ValueError(
            "The knowledge-base folder contains "
            "no supported documents."
        )

    return documents

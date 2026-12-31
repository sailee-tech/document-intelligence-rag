"""PDF -> pages -> parent sections -> small child chunks."""
import io

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from .config import Settings


def load_pdf(data: bytes, source: str, settings: Settings) -> list[Document]:
    """Return child chunks. Each carries its parent section in metadata."""
    parent_splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.parent_size, chunk_overlap=0)
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.child_size, chunk_overlap=settings.child_overlap)

    chunks: list[Document] = []
    for page_no, page in enumerate(PdfReader(io.BytesIO(data)).pages, start=1):
        text = (page.extract_text() or "").strip()
        for p_no, parent in enumerate(parent_splitter.split_text(text)):
            for child in child_splitter.split_text(parent):
                chunks.append(Document(page_content=child, metadata={
                    "source": source,
                    "page": page_no,
                    "parent_id": f"{source}:{page_no}:{p_no}",
                    "parent": parent,
                }))
    if not chunks:
        raise ValueError("No extractable text. Scanned PDFs need OCR first.")
    return chunks

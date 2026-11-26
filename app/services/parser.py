import io
import re
from pathlib import Path
from app.models import DocumentChunk

try:
    from pypdf import PdfReader
except ImportError:  # pragma: no cover
    PdfReader = None


def _clean_text(text: str) -> str:
    """Normalize whitespace while preserving paragraph breaks."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_text_with_overlap(text: str, chunk_size: int = 400, overlap: int = 80) -> list[str]:
    """Split text into overlapping chunks, preferring sentence or paragraph boundaries."""
    cleaned = _clean_text(text)
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    step_back = min(overlap, chunk_size // 2)

    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))
        if end < len(cleaned):
            # Prefer splitting on paragraph or sentence boundary near the end of the window
            window = cleaned[start:end]
            for sep in ("\n\n", "\n", "。", "！", "？", ". ", "; "):
                idx = window.rfind(sep)
                if idx > chunk_size * 0.5:
                    end = start + idx + len(sep)
                    break

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= len(cleaned):
            break
        start = max(end - step_back, start + 1)

    return chunks


def extract_pages(filename: str, raw_bytes: bytes) -> list[tuple[int, str]]:
    """Extract (page_number, text) pairs from TXT, Markdown, or PDF bytes."""
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        if PdfReader is None:
            raise RuntimeError("pypdf is required to parse PDF files.")
        reader = PdfReader(io.BytesIO(raw_bytes))
        pages: list[tuple[int, str]] = []
        for idx, page in enumerate(reader.pages, start=1):
            text = _clean_text(page.extract_text() or "")
            if text:
                pages.append((idx, text))
        return pages

    if suffix in {".txt", ".md", ".markdown", ".csv", ".log"}:
        text = raw_bytes.decode("utf-8", errors="ignore")
        return [(1, _clean_text(text))] if text.strip() else []

    raise ValueError(f"Unsupported file type: {suffix or 'unknown'}. Supported: .pdf, .md, .txt")


def parse_document(
    doc_id: str,
    filename: str,
    raw_bytes: bytes,
    chunk_size: int = 400,
    overlap: int = 80,
) -> list[DocumentChunk]:
    """Parse a document into indexed DocumentChunk objects with page metadata."""
    pages = extract_pages(filename, raw_bytes)
    chunks: list[DocumentChunk] = []
    chunk_index = 0

    for page_num, page_text in pages:
        for piece in split_text_with_overlap(page_text, chunk_size=chunk_size, overlap=overlap):
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc_id}_c{chunk_index}",
                    doc_id=doc_id,
                    filename=filename,
                    page=page_num,
                    chunk_index=chunk_index,
                    content=piece,
                )
            )
            chunk_index += 1

    return chunks

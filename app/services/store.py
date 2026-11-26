import json
import uuid
from pathlib import Path

from app.config import settings
from app.models import DocumentChunk, DocumentInfo
from app.services.parser import parse_document
from app.services.retriever import HybridRetriever


class KnowledgeStore:
    """Manages document persistence and keeps the hybrid retriever synchronized."""

    def __init__(self, data_dir: Path | None = None) -> None:
        self.data_dir = data_dir or settings.data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.data_dir / "chunks.json"
        self.documents: dict[str, DocumentInfo] = {}
        self.chunks: list[DocumentChunk] = []
        self.retriever = HybridRetriever()
        self._load()

    def _load(self) -> None:
        if not self.index_path.exists():
            return
        try:
            raw = json.loads(self.index_path.read_text(encoding="utf-8"))
            self.documents = {
                item["doc_id"]: DocumentInfo(**item) for item in raw.get("documents", [])
            }
            self.chunks = [DocumentChunk(**item) for item in raw.get("chunks", [])]
            self.retriever.build(self.chunks)
        except Exception:
            self.documents = {}
            self.chunks = []

    def _save(self) -> None:
        payload = {
            "documents": [doc.model_dump() for doc in self.documents.values()],
            "chunks": [chunk.model_dump() for chunk in self.chunks],
        }
        self.index_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def ingest_bytes(self, filename: str, raw_bytes: bytes) -> DocumentInfo:
        doc_id = uuid.uuid4().hex[:10]
        new_chunks = parse_document(
            doc_id=doc_id,
            filename=filename,
            raw_bytes=raw_bytes,
            chunk_size=settings.chunk_size,
            overlap=settings.chunk_overlap,
        )
        if not new_chunks:
            raise ValueError(f"No readable text extracted from '{filename}'.")

        info = DocumentInfo(
            doc_id=doc_id,
            filename=filename,
            chunk_count=len(new_chunks),
            char_count=sum(len(c.content) for c in new_chunks),
        )
        self.documents[doc_id] = info
        self.chunks.extend(new_chunks)
        self.retriever.build(self.chunks)
        self._save()
        return info

    def delete_document(self, doc_id: str) -> bool:
        if doc_id not in self.documents:
            return False
        del self.documents[doc_id]
        self.chunks = [c for c in self.chunks if c.doc_id != doc_id]
        self.retriever.build(self.chunks)
        self._save()
        return True

    def list_documents(self) -> list[DocumentInfo]:
        return list(self.documents.values())

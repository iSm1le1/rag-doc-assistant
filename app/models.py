from typing import Literal
from pydantic import BaseModel, Field


class DocumentChunk(BaseModel):
    """A single indexed text chunk with source metadata for citation."""

    chunk_id: str
    doc_id: str
    filename: str
    page: int = 1
    chunk_index: int
    content: str


class DocumentInfo(BaseModel):
    """Summary metadata for an uploaded or ingested document."""

    doc_id: str
    filename: str
    chunk_count: int
    char_count: int


class RetrievalHit(BaseModel):
    """A retrieved chunk with its score and retrieval channel details."""

    chunk: DocumentChunk
    score: float
    bm25_score: float = 0.0
    vector_score: float = 0.0
    rerank_score: float = 0.0


class ChatMessage(BaseModel):
    """A single turn in multi-turn conversation history."""

    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    """Request payload for RAG chat and streaming endpoints."""

    query: str = Field(..., min_length=1, max_length=2000)
    mode: Literal["hybrid", "bm25", "vector"] = "hybrid"
    use_rerank: bool = True
    top_k: int = Field(default=4, ge=1, le=20)
    history: list[ChatMessage] = Field(default_factory=list)


class Citation(BaseModel):
    """Citation metadata returned alongside generated answers."""

    chunk_id: str
    filename: str
    page: int
    score: float
    snippet: str


class ChatResponse(BaseModel):
    """Non-streaming RAG response with answer text and grounded citations."""

    answer: str
    citations: list[Citation]
    mode: str
    used_llm: bool

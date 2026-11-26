from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.models import ChatRequest, ChatResponse, DocumentInfo
from app.services.llm import build_citations, generate_answer, is_llm_configured, stream_answer
from app.services.store import KnowledgeStore

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title="RAG Doc Assistant",
    description="Hybrid Retrieval (BM25 + Vector + RRF + Rerank) Knowledge Base QA System",
    version="1.0.0",
)

store = KnowledgeStore()

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="UI not found")
    return FileResponse(index_file)


@app.get("/api/health")
async def health() -> dict[str, object]:
    return {
        "status": "ok",
        "documents": len(store.documents),
        "chunks": len(store.chunks),
        "llm_configured": is_llm_configured(),
    }


@app.get("/api/documents", response_model=list[DocumentInfo])
async def list_documents() -> list[DocumentInfo]:
    return store.list_documents()


@app.post("/api/documents", response_model=DocumentInfo)
async def upload_document(file: UploadFile = File(...)) -> DocumentInfo:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename")
    raw_bytes = await file.read()
    try:
        return store.ingest_bytes(file.filename, raw_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/documents/{doc_id}")
async def delete_document(doc_id: str) -> dict[str, bool]:
    deleted = store.delete_document(doc_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found")
    return {"deleted": True}


@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    hits = store.retriever.retrieve(
        query=req.query,
        top_k=req.top_k,
        mode=req.mode,
        use_rerank=req.use_rerank,
    )
    answer, used_llm = await generate_answer(req.query, hits, req.history)
    return ChatResponse(
        answer=answer,
        citations=build_citations(hits),
        mode=req.mode,
        used_llm=used_llm,
    )


@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest) -> StreamingResponse:
    hits = store.retriever.retrieve(
        query=req.query,
        top_k=req.top_k,
        mode=req.mode,
        use_rerank=req.use_rerank,
    )
    return StreamingResponse(
        stream_answer(req.query, hits, req.history),
        media_type="text/event-stream",
    )

from app.models import DocumentChunk
from app.services.retriever import HybridRetriever


def _sample_chunks() -> list[DocumentChunk]:
    return [
        DocumentChunk(
            chunk_id="c1",
            doc_id="d1",
            filename="rag.md",
            page=1,
            chunk_index=0,
            content="混合检索结合了 BM25 关键词检索和向量语义检索，并通过 RRF 算法融合排序。",
        ),
        DocumentChunk(
            chunk_id="c2",
            doc_id="d1",
            filename="rag.md",
            page=2,
            chunk_index=1,
            content="FastAPI 是一个高性能 Python Web 框架，支持异步与 SSE 流式输出。",
        ),
        DocumentChunk(
            chunk_id="c3",
            doc_id="d2",
            filename="agent.md",
            page=1,
            chunk_index=0,
            content="AI Agent 通过受限沙箱执行生成的代码并捕获异常信息。",
        ),
    ]


def test_hybrid_retriever_ranks_relevant_chunk_first() -> None:
    retriever = HybridRetriever()
    retriever.build(_sample_chunks())

    hits = retriever.retrieve("RRF 混合检索怎么融合", top_k=2, mode="hybrid", use_rerank=True)
    assert len(hits) >= 1
    assert hits[0].chunk.chunk_id == "c1"


def test_bm25_and_vector_modes_work() -> None:
    retriever = HybridRetriever()
    retriever.build(_sample_chunks())

    bm25_hits = retriever.retrieve("受限沙箱", top_k=1, mode="bm25", use_rerank=False)
    vec_hits = retriever.retrieve("受限沙箱", top_k=1, mode="vector", use_rerank=False)
    assert bm25_hits[0].chunk.chunk_id == "c3"
    assert vec_hits[0].chunk.chunk_id == "c3"

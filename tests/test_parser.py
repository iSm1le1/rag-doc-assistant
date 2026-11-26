from app.services.parser import parse_document, split_text_with_overlap


def test_split_text_with_overlap_preserves_content() -> None:
    text = "第一段介绍RAG架构原理。\n\n第二段介绍BM25与向量融合。\n\n第三段介绍Rerank重排与引用溯源。"
    chunks = split_text_with_overlap(text, chunk_size=22, overlap=6)
    assert len(chunks) >= 2
    assert any("RAG" in c for c in chunks)
    assert any("Rerank" in c for c in chunks)


def test_parse_markdown_document_assigns_metadata() -> None:
    raw = "# 标题\n\n这是测试内容，用于验证文档解析与切片元数据生成。".encode("utf-8")
    chunks = parse_document("doc1", "notes.md", raw, chunk_size=100, overlap=20)
    assert len(chunks) == 1
    assert chunks[0].doc_id == "doc1"
    assert chunks[0].filename == "notes.md"
    assert chunks[0].page == 1

from pathlib import Path
from fastapi.testclient import TestClient

from app.main import app, store
from app.services.store import KnowledgeStore


def test_document_upload_chat_and_delete(tmp_path: Path, monkeypatch) -> None:
    test_store = KnowledgeStore(data_dir=tmp_path)
    monkeypatch.setattr("app.main.store", test_store)
    _ = store  # keep import referenced

    client = TestClient(app)

    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"

    upload = client.post(
        "/api/documents",
        files={"file": ("guide.md", b"RAG uses BM25 and Vector retrieval with RRF.", "text/markdown")},
    )
    assert upload.status_code == 200
    doc_id = upload.json()["doc_id"]

    chat = client.post("/api/chat", json={"query": "What does RAG use?", "mode": "hybrid", "top_k": 2})
    assert chat.status_code == 200
    body = chat.json()
    assert len(body["citations"]) == 1
    assert body["citations"][0]["filename"] == "guide.md"

    deleted = client.delete(f"/api/documents/{doc_id}")
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True

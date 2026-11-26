import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.services.parser import parse_document
from app.services.retriever import HybridRetriever


def evaluate_mode(
    retriever: HybridRetriever,
    dataset: list[dict[str, str]],
    mode: str,
    use_rerank: bool,
    top_k: int = 3,
) -> tuple[float, float]:
    recall_hits = 0
    mrr_sum = 0.0

    for item in dataset:
        hits = retriever.retrieve(item["query"], top_k=top_k, mode=mode, use_rerank=use_rerank)
        matched_rank = None
        for rank, hit in enumerate(hits, start=1):
            if (
                hit.chunk.filename == item["expected_file"]
                and item["expected_keyword"].lower() in hit.chunk.content.lower()
            ):
                matched_rank = rank
                break

        if matched_rank is not None:
            recall_hits += 1
            mrr_sum += 1.0 / matched_rank

    total = len(dataset)
    return recall_hits / total, mrr_sum / total


def main() -> None:
    docs_dir = ROOT / "eval" / "sample_docs"
    dataset = json.loads((ROOT / "eval" / "dataset.json").read_text(encoding="utf-8"))

    chunks = []
    for idx, path in enumerate(sorted(docs_dir.glob("*.md"))):
        chunks.extend(
            parse_document(
                doc_id=f"eval_{idx}",
                filename=path.name,
                raw_bytes=path.read_bytes(),
                chunk_size=260,
                overlap=60,
            )
        )

    retriever = HybridRetriever()
    retriever.build(chunks)

    configs = [
        ("BM25 only", "bm25", False),
        ("Vector only", "vector", False),
        ("Hybrid (RRF)", "hybrid", False),
        ("Hybrid + Rerank", "hybrid", True),
    ]

    print(f"Indexed {len(chunks)} chunks across {len(list(docs_dir.glob('*.md')))} sample docs.")
    print(f"Evaluating {len(dataset)} queries at Top-3:\n")
    print(f"{'Strategy':<18} | {'Recall@3':>8} | {'MRR@3':>8}")
    print("-" * 41)
    for label, mode, rerank in configs:
        recall, mrr = evaluate_mode(retriever, dataset, mode=mode, use_rerank=rerank, top_k=3)
        print(f"{label:<18} | {recall:>7.1%} | {mrr:>8.4f}")


if __name__ == "__main__":
    main()

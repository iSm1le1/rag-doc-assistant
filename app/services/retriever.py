import hashlib
import math
import re
from collections import Counter
from typing import Iterable

import httpx

from app.config import settings
from app.models import DocumentChunk, RetrievalHit

_TOKEN_RE = re.compile(r"[A-Za-z0-9_+#.-]+|[\u4e00-\u9fff]")


def tokenize(text: str) -> list[str]:
    """Tokenize mixed Chinese/English text into lowercase words, CJK unigrams, and CJK bigrams."""
    raw_tokens = _TOKEN_RE.findall(text.lower())
    tokens: list[str] = []
    cjk_run: list[str] = []

    def flush_cjk() -> None:
        if not cjk_run:
            return
        tokens.extend(cjk_run)
        for i in range(len(cjk_run) - 1):
            tokens.append(cjk_run[i] + cjk_run[i + 1])
        cjk_run.clear()

    for tok in raw_tokens:
        if "\u4e00" <= tok <= "\u9fff":
            cjk_run.append(tok)
        else:
            flush_cjk()
            tokens.append(tok)
    flush_cjk()
    return tokens


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return vec
    return [v / norm for v in vec]


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _local_hash_embedding(text: str, dim: int = 256) -> list[float]:
    """Deterministic feature-hashed vector embedding for offline/fallback semantic matching."""
    vec = [0.0] * dim
    tokens = tokenize(text)
    if not tokens:
        return vec

    counts = Counter(tokens)
    for token, tf in counts.items():
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[bucket] += sign * (1.0 + math.log1p(tf))
    return _l2_normalize(vec)


class BM25Index:
    """Pure-Python Okapi BM25 retriever."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.chunks: list[DocumentChunk] = []
        self.doc_freqs: list[Counter[str]] = []
        self.doc_lens: list[int] = []
        self.avg_dl: float = 0.0
        self.idf: dict[str, float] = {}

    def build(self, chunks: Iterable[DocumentChunk]) -> None:
        self.chunks = list(chunks)
        self.doc_freqs = []
        self.doc_lens = []
        df: Counter[str] = Counter()

        for chunk in self.chunks:
            tokens = tokenize(chunk.content)
            tf = Counter(tokens)
            self.doc_freqs.append(tf)
            self.doc_lens.append(len(tokens))
            for term in tf:
                df[term] += 1

        n_docs = len(self.chunks)
        self.avg_dl = sum(self.doc_lens) / n_docs if n_docs else 0.0
        self.idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        if not self.chunks:
            return []
        q_tokens = tokenize(query)
        if not q_tokens:
            return []

        scores: list[tuple[int, float]] = []
        for idx, tf in enumerate(self.doc_freqs):
            dl = self.doc_lens[idx]
            score = 0.0
            for term in q_tokens:
                if term not in tf:
                    continue
                idf = self.idf.get(term, 0.0)
                freq = tf[term]
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / (self.avg_dl or 1.0)))
                score += idf * (freq * (self.k1 + 1.0)) / (denom or 1.0)
            if score > 0.0:
                scores.append((idx, score))

        scores.sort(key=lambda item: item[1], reverse=True)
        return scores[:top_k]


class VectorIndex:
    """Dense vector index supporting remote Embedding API or local deterministic fallback."""

    def __init__(self) -> None:
        self.chunks: list[DocumentChunk] = []
        self.vectors: list[list[float]] = []

    @staticmethod
    def _use_remote_embeddings() -> bool:
        return bool(settings.embedding_api_key and settings.embedding_base_url)

    def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if self._use_remote_embeddings():
            try:
                url = settings.embedding_base_url.rstrip("/") + "/embeddings"
                headers = {"Authorization": f"Bearer {settings.embedding_api_key}"}
                payload = {"model": settings.embedding_model, "input": texts}
                with httpx.Client(timeout=20.0) as client:
                    resp = client.post(url, json=payload, headers=headers)
                    resp.raise_for_status()
                    data = resp.json()["data"]
                    return [_l2_normalize(item["embedding"]) for item in data]
            except Exception:
                # Gracefully degrade to local deterministic vectors if remote API fails
                pass
        return [_local_hash_embedding(t) for t in texts]

    def build(self, chunks: Iterable[DocumentChunk]) -> None:
        self.chunks = list(chunks)
        self.vectors = self._embed_texts([c.content for c in self.chunks])

    def search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        if not self.chunks:
            return []
        q_vec = self._embed_texts([query])[0]
        scores: list[tuple[int, float]] = []
        for idx, vec in enumerate(self.vectors):
            sim = _cosine_similarity(q_vec, vec)
            if sim > 0.0:
                scores.append((idx, sim))
        scores.sort(key=lambda item: item[1], reverse=True)
        return scores[:top_k]


class HybridRetriever:
    """Combines BM25 and Vector retrieval via Reciprocal Rank Fusion (RRF) and lightweight reranking."""

    def __init__(self) -> None:
        self.chunks: list[DocumentChunk] = []
        self.bm25 = BM25Index()
        self.vector = VectorIndex()

    def build(self, chunks: Iterable[DocumentChunk]) -> None:
        self.chunks = list(chunks)
        self.bm25.build(self.chunks)
        self.vector.build(self.chunks)

    @staticmethod
    def _rerank_score(query: str, content: str, base_score: float) -> float:
        """Compute a lightweight lexical + phrase coverage rerank score."""
        q_lower = query.lower().strip()
        c_lower = content.lower()
        q_tokens = set(tokenize(query))
        c_tokens = set(tokenize(content))

        coverage = len(q_tokens & c_tokens) / max(len(q_tokens), 1)
        exact_bonus = 0.25 if q_lower and q_lower in c_lower else 0.0
        return base_score + 0.5 * coverage + exact_bonus

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        mode: str = "hybrid",
        use_rerank: bool = True,
    ) -> list[RetrievalHit]:
        if not self.chunks:
            return []

        candidate_k = max(top_k * 3, 12)
        bm25_hits = self.bm25.search(query, top_k=candidate_k) if mode in {"hybrid", "bm25"} else []
        vec_hits = self.vector.search(query, top_k=candidate_k) if mode in {"hybrid", "vector"} else []

        bm25_map = dict(bm25_hits)
        vec_map = dict(vec_hits)
        fused_scores: dict[int, float] = {}

        if mode == "bm25":
            for idx, score in bm25_hits:
                fused_scores[idx] = score
        elif mode == "vector":
            for idx, score in vec_hits:
                fused_scores[idx] = score
        else:
            # Reciprocal Rank Fusion (k=60) balances sparse and dense rank scales
            rrf_k = 60.0
            for rank, (idx, _) in enumerate(bm25_hits, start=1):
                fused_scores[idx] = fused_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)
            for rank, (idx, _) in enumerate(vec_hits, start=1):
                fused_scores[idx] = fused_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)

        hits: list[RetrievalHit] = []
        for idx, base_score in fused_scores.items():
            chunk = self.chunks[idx]
            rerank = (
                self._rerank_score(query, chunk.content, base_score)
                if use_rerank
                else base_score
            )
            hits.append(
                RetrievalHit(
                    chunk=chunk,
                    score=round(rerank if use_rerank else base_score, 4),
                    bm25_score=round(bm25_map.get(idx, 0.0), 4),
                    vector_score=round(vec_map.get(idx, 0.0), 4),
                    rerank_score=round(rerank, 4),
                )
            )

        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]

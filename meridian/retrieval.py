"""Hybrid retrieval engine: BM25 lexical scoring + dense cosine vector + RRF + reranking.

Includes PostgreSQL + pgvector + tsvector DDL for Docker/production deployment alongside
a fast deterministic in-memory implementation for zero-Docker CI and benchmarking.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from meridian.corpus import OPEN_EO_CORPUS, DocChunk

PGVECTOR_SCHEMA_SQL = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS knowledge_chunks (
    doc_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    category TEXT NOT NULL,
    source_url TEXT NOT NULL,
    content TEXT NOT NULL,
    embedding VECTOR(384) NOT NULL,
    tsv TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', title || ' ' || content)) STORED
);
CREATE INDEX IF NOT EXISTS idx_chunks_tsv ON knowledge_chunks USING GIN (tsv);
CREATE INDEX IF NOT EXISTS idx_chunks_embedding ON knowledge_chunks USING hnsw (embedding vector_cosine_ops);
"""

TOKEN_RE = re.compile(r"[a-z0-9_:\-\.]+")


def tokenize(text: str) -> list[str]:
    """Lowercase tokenizer preserving technical identifiers like EPSG:32634, S2A, B08, SCL."""
    return [tok.strip(".,:;-") for tok in TOKEN_RE.findall(text.lower()) if len(tok.strip(".,:;-")) > 1]


class Embedder(Protocol):
    """Protocol implemented by both deterministic hashing embedder (CI) and Hugging Face SentenceTransformer."""

    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


class SemanticNgramEmbedder:
    """Fast deterministic char-trigram dense embedder simulating semantic vector overlap without 400 MB downloads.

    Captures morphological/semantic proximity (e.g., 'vegetation'/'vegetated', 'clouds'/'cloudy',
    'elevation'/'elevations') while naturally under-weighting rare exact acronyms—realistically
    demonstrating why Hybrid BM25 + Vector + RRF outperforms vector-only retrieval.
    """

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        cleaned = re.sub(r"[^a-z ]+", " ", text.lower())
        padded = f" {cleaned} "
        for i in range(max(0, len(padded) - 3)):
            gram = padded[i : i + 4]
            if gram.strip():
                h = int(hashlib.blake2b(gram.encode(), digest_size=4).hexdigest(), 16)
                idx = h % self.dim
                sign = 1.0 if (h & 1) == 0 else -1.0
                vec[idx] += sign
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 1e-8 else vec

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._encode_one(t) for t in texts], axis=0)


class HuggingFaceEmbedder:
    """Optional real Hugging Face SentenceTransformer embedder (used locally or on Google Colab GPU)."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.dim = int(self.model.get_sentence_embedding_dimension())

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype=np.float32)


@dataclass(frozen=True)
class RetrievalHit:
    chunk: DocChunk
    score: float
    bm25_rank: int | None
    vector_rank: int | None
    mode: str


class HybridRetriever:
    """Supports vector-only, bm25-only, hybrid RRF, and hybrid RRF + reranking."""

    def __init__(
        self,
        chunks: tuple[DocChunk, ...] = OPEN_EO_CORPUS,
        embedder: Embedder | None = None,
        k1: float = 1.5,
        b: float = 0.75,
        rrf_k: int = 20,
    ) -> None:
        self.chunks = chunks
        self.embedder = embedder or SemanticNgramEmbedder()
        self.k1 = k1
        self.b = b
        self.rrf_k = rrf_k

        self._doc_tokens: list[list[str]] = [tokenize(f"{c.title} {c.text}") for c in chunks]
        self._doc_tfs: list[Counter[str]] = [Counter(toks) for toks in self._doc_tokens]
        self._avg_dl = sum(len(t) for t in self._doc_tokens) / max(1, len(chunks))
        df: Counter[str] = Counter()
        for tf in self._doc_tfs:
            for term in tf:
                df[term] += 1
        n = len(chunks)
        self._idf = {term: math.log((n - freq + 0.5) / (freq + 0.5) + 1.0) for term, freq in df.items()}
        self._embeddings = self.embedder.embed([f"{c.title}. {c.text}" for c in chunks])

    def _bm25_scores(self, query: str) -> list[float]:
        q_toks = tokenize(query)
        scores: list[float] = []
        for idx, tf in enumerate(self._doc_tfs):
            dl = len(self._doc_tokens[idx])
            s = 0.0
            for term in q_toks:
                if term not in tf:
                    continue
                idf = self._idf.get(term, 0.0)
                freq = tf[term]
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / max(1.0, self._avg_dl)))
                s += idf * (freq * (self.k1 + 1.0)) / denom
            scores.append(s)
        return scores

    def _vector_scores(self, query: str) -> list[float]:
        q_vec = self.embedder.embed([query])[0]
        sims = self._embeddings @ q_vec
        return [float(x) for x in sims]

    def _rerank_bonus(self, query: str, chunk: DocChunk) -> float:
        """Lightweight deterministic cross-attention/phrase reranker (swap for CrossEncoder on Colab GPU)."""
        q_toks = set(tokenize(query))
        if not q_toks:
            return 0.0
        title_toks = set(tokenize(chunk.title))
        body_toks = set(tokenize(chunk.text))
        title_overlap = len(q_toks & title_toks) / len(q_toks)
        body_overlap = len(q_toks & body_toks) / len(q_toks)
        # Strong bonus for exact alphanumeric codes (e.g. EPSG:32634, B08, SCL, RVI, SNAPHU)
        exact_codes = [t for t in q_toks if any(ch.isdigit() for ch in t) or t in {"snaphu", "isce3", "scl", "rvi", "cog", "zarr", "stac", "mcp", "rrf", "egm2008", "mintpy"}]
        code_hit = sum(1 for c in exact_codes if c in body_toks or c in title_toks) / max(1, len(exact_codes))
        return 0.45 * title_overlap + 0.30 * body_overlap + (0.40 * code_hit if exact_codes else 0.0)

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        mode: str = "hybrid_rerank",
    ) -> list[RetrievalHit]:
        """Retrieve top_k chunks using `vector_only`, `bm25_only`, `hybrid_rrf`, or `hybrid_rerank`."""
        bm25 = self._bm25_scores(query)
        vec = self._vector_scores(query)

        bm25_order = sorted(range(len(self.chunks)), key=lambda i: bm25[i], reverse=True)
        vec_order = sorted(range(len(self.chunks)), key=lambda i: vec[i], reverse=True)

        bm25_rank = {idx: r + 1 for r, idx in enumerate(bm25_order)}
        vec_rank = {idx: r + 1 for r, idx in enumerate(vec_order)}

        scored: list[tuple[int, float]] = []
        for idx in range(len(self.chunks)):
            if mode == "vector_only":
                score = vec[idx]
            elif mode == "bm25_only":
                score = bm25[idx]
            else:
                # Reciprocal Rank Fusion (RRF)
                rrf = (1.0 / (self.rrf_k + vec_rank[idx])) + (
                    1.0 / (self.rrf_k + bm25_rank[idx]) if bm25[idx] > 0 else 0.0
                )
                score = rrf + (0.08 * self._rerank_bonus(query, self.chunks[idx]) if mode == "hybrid_rerank" else 0.0)
            scored.append((idx, score))

        scored.sort(key=lambda item: item[1], reverse=True)
        return [
            RetrievalHit(
                chunk=self.chunks[idx],
                score=round(float(sc), 5),
                bm25_rank=bm25_rank[idx] if bm25[idx] > 0 else None,
                vector_rank=vec_rank[idx],
                mode=mode,
            )
            for idx, sc in scored[:top_k]
        ]

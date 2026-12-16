"""BM25, FAISS dense search, reciprocal rank fusion and cross-encoder rerank.

The four configurations compared in results/retrieval.json:

    bm25            BM25 only
    dense           FAISS (bge-small, inner product on normalised vectors) only
    hybrid          BM25 + FAISS fused with RRF
    hybrid_rerank   hybrid, then the top candidates reranked by a cross-encoder

Encoders are passed in, so tests can use small deterministic fakes and stay
offline.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

from . import config
from .chunking import model_text

MODES = ("bm25", "dense", "hybrid", "hybrid_rerank")

_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    "a an and are as at be but by can do does for from how i if in into is it its me my no not of on or so "
    "that the their then there these this to was what when where which who why will with you your".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _WORD.findall(text.lower()) if t not in _STOP]


class BM25:
    """Okapi BM25 over pre-tokenised documents."""

    def __init__(self, docs: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = np.array([len(d) for d in docs], dtype=np.float32)
        self.avg = float(self.len.mean()) if len(docs) else 0.0
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: Sequence[str]) -> np.ndarray:
        out = np.zeros(len(self.tf), dtype=np.float32)
        for t in set(query):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i, tf in enumerate(self.tf):
                f = tf.get(t)
                if f:
                    norm = self.k1 * (1 - self.b + self.b * self.len[i] / self.avg)
                    out[i] += idf * f * (self.k1 + 1) / (f + norm)
        return out

    def top(self, query: Sequence[str], k: int) -> list[tuple[int, float]]:
        s = self.scores(query)
        order = np.argsort(-s, kind="stable")[:k]
        return [(int(i), float(s[i])) for i in order if s[i] > 0]


def rrf(rankings: Sequence[Sequence[int]], k: int = config.RRF_K) -> list[tuple[int, float]]:
    """Reciprocal rank fusion: score(d) = sum over lists of 1 / (k + rank), rank from 1.

    Ties are broken by the first list a document appeared in, then by its rank there,
    so the output is deterministic.
    """
    scores: dict[int, float] = {}
    first_seen: dict[int, tuple[int, int]] = {}
    for li, ranking in enumerate(rankings):
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
            first_seen.setdefault(doc, (li, rank))
    return sorted(scores.items(), key=lambda x: (-x[1], first_seen[x[0]]))


class Embedder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray: ...


class Scorer(Protocol):
    def score(self, query: str, passages: list[str]) -> np.ndarray: ...


class STEmbedder:
    """sentence-transformers bi-encoder, L2-normalised output."""

    def __init__(self, name: str = config.EMBED_MODEL, query_prefix: str = config.QUERY_PREFIX):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(name, device="cpu")
        self.query_prefix = query_prefix

    def encode(self, texts: list[str]) -> np.ndarray:
        v = self.model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(v, dtype="float32")

    def encode_query(self, q: str) -> np.ndarray:
        return self.encode([self.query_prefix + q])


class CrossEncoderScorer:
    def __init__(self, name: str = config.RERANK_MODEL, max_length: int = 512):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(name, max_length=max_length, device="cpu")

    def score(self, query: str, passages: list[str]) -> np.ndarray:
        return np.asarray(self.model.predict([(query, p) for p in passages], show_progress_bar=False))


class DenseIndex:
    def __init__(self, vectors: np.ndarray):
        import faiss

        vectors = np.ascontiguousarray(vectors, dtype="float32")
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    @classmethod
    def load(cls, path: Path) -> "DenseIndex":
        import faiss

        obj = cls.__new__(cls)
        obj.index = faiss.read_index(str(path))
        return obj

    def save(self, path: Path) -> None:
        import faiss

        faiss.write_index(self.index, str(path))

    def top(self, qvec: np.ndarray, k: int) -> list[tuple[int, float]]:
        scores, ids = self.index.search(np.ascontiguousarray(qvec.reshape(1, -1), dtype="float32"), k)
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]


@dataclass
class Hit:
    chunk: dict
    score: float
    rerank: float | None = None


class Retriever:
    def __init__(self, chunks: list[dict], dense: DenseIndex, embed_query, reranker: Scorer | None):
        self.chunks = chunks
        self.dense = dense
        self.embed_query = embed_query
        self.reranker = reranker
        self.bm25 = BM25([tokenize(model_text(c)) for c in chunks])

    @classmethod
    def from_artifacts(cls, folder: Path = config.ARTIFACTS, with_reranker: bool = True) -> "Retriever":
        # Load torch-based models before faiss: on macOS the two ship their own
        # OpenMP runtimes and loading faiss first segfaults on the first encode.
        emb = STEmbedder()
        reranker = CrossEncoderScorer() if with_reranker else None
        chunks = json.loads((folder / "chunks.json").read_text())
        dense = DenseIndex.load(folder / "faiss.index")
        return cls(chunks, dense, emb.encode_query, reranker)

    def search(self, query: str, mode: str = "hybrid_rerank", k: int = 10,
               candidates: int = config.RERANK_CANDIDATES) -> list[Hit]:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
        n1 = config.FIRST_STAGE_K
        if mode == "bm25":
            ranked = self.bm25.top(tokenize(query), max(k, n1))
        elif mode == "dense":
            ranked = self.dense.top(self.embed_query(query), max(k, n1))
        else:
            lex = [i for i, _ in self.bm25.top(tokenize(query), n1)]
            vec = [i for i, _ in self.dense.top(self.embed_query(query), n1)]
            ranked = rrf([vec, lex])
        hits = [Hit(self.chunks[i], s) for i, s in ranked]
        if mode == "hybrid_rerank":
            if self.reranker is None:
                raise RuntimeError("hybrid_rerank needs a reranker")
            hits = hits[: max(candidates, k)]
            if hits:
                r = self.reranker.score(query, [model_text(h.chunk) for h in hits])
                for h, v in zip(hits, r):
                    h.rerank = float(v)
                hits.sort(key=lambda h: -h.rerank)
        return hits[:k]

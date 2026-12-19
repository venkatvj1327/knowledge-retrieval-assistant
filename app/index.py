"""Embedding, re-ranking and index persistence.

Index = chunks + dense vectors (faiss IndexFlatIP over normalised vectors) + BM25.
Built once per (chunking, embedding model) and cached under index/.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from app.config import INDEX_DIR
from app.ingest import Chunk, load_corpus

HF_IDS = {
    "bge-base-en-v1.5": "BAAI/bge-base-en-v1.5",
    "e5-base-v2": "intfloat/e5-base-v2",
}
# Query/passage prefixes each model was trained with.
PREFIXES = {
    "bge-base-en-v1.5": ("Represent this sentence for searching relevant passages: ", ""),
    "e5-base-v2": ("query: ", "passage: "),
}
RERANKER_ID = "BAAI/bge-reranker-base"

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-.][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    """Lowercase tokens that keep error codes, SKUs and version numbers whole (E-4071, XR-700-A, 1.4)."""
    return _TOKEN_RE.findall(text.lower())


class Embedder:
    def __init__(self, name: str):
        from sentence_transformers import SentenceTransformer
        self.name = name
        self.model = SentenceTransformer(HF_IDS[name])
        self.q_prefix, self.p_prefix = PREFIXES[name]
        self._qcache: dict[str, np.ndarray] = {}  # memo: sweeps re-ask the same questions

    def _encode(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        return self._encode([self.p_prefix + t for t in texts])

    def encode_query(self, query: str) -> np.ndarray:
        if query not in self._qcache:
            self._qcache[query] = self._encode([self.q_prefix + query])[0]
        return self._qcache[query]


class Reranker:
    def __init__(self):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(RERANKER_ID, max_length=256)  # chunks are short (~40 words)
        self._cache: dict[tuple[str, str], float] = {}

    def score(self, query: str, texts: list[str]) -> np.ndarray:
        """Cross-encoder scores, memoised per (query, text) so threshold and context sweeps are cheap."""
        missing = [t for t in texts if (query, t) not in self._cache]
        if missing:
            scores = self.model.predict([(query, t) for t in missing], show_progress_bar=False, batch_size=8)
            for t, sc in zip(missing, scores):
                self._cache[(query, t)] = float(sc)
        return np.asarray([self._cache[(query, t)] for t in texts], dtype=np.float32)


@dataclass
class Index:
    key: str
    chunks: list[Chunk]
    emb: np.ndarray
    faiss_index: faiss.IndexFlatIP
    bm25: BM25Okapi
    embedder_name: str
    _embedder: Embedder | None = None

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = Embedder(self.embedder_name)
        return self._embedder

    def dense_scores(self, query: str) -> np.ndarray:
        """Cosine score for every chunk (full scan, so access filtering can happen before ranking)."""
        q = self.embedder.encode_query(query).reshape(1, -1)
        n = len(self.chunks)
        dist, ids = self.faiss_index.search(q, n)
        out = np.zeros(n, dtype=np.float32)
        out[ids[0]] = dist[0]
        return out

    def bm25_scores(self, query: str) -> np.ndarray:
        return np.asarray(self.bm25.get_scores(tokenize(query)), dtype=np.float32)


_CACHE: dict[str, Index] = {}


def build_index(chunking: str, dense_model: str, stale_after_days: int, reference_date: str,
                force: bool = False) -> Index:
    key = f"{chunking.replace(':', '')}__{dense_model}"
    if key in _CACHE and not force:
        return _CACHE[key]
    folder: Path = INDEX_DIR / key
    chunks = load_corpus(chunking, stale_after_days, reference_date)

    if folder.exists() and not force:
        emb = np.load(folder / "emb.npy")
        loaded = [Chunk(**d) for d in json.loads((folder / "chunks.json").read_text())]
        assert [c.id for c in loaded] == [c.id for c in chunks], "stale index: rebuild with --force"
        chunks = loaded
    else:
        folder.mkdir(parents=True, exist_ok=True)
        emb = Embedder(dense_model).encode_passages([c.text for c in chunks])
        np.save(folder / "emb.npy", emb)
        (folder / "chunks.json").write_text(json.dumps([c.to_dict() for c in chunks]), encoding="utf-8")

    faiss_index = faiss.IndexFlatIP(emb.shape[1])
    faiss_index.add(emb)
    bm25 = BM25Okapi([tokenize(c.text) for c in chunks])
    idx = Index(key=key, chunks=chunks, emb=emb, faiss_index=faiss_index, bm25=bm25, embedder_name=dense_model)
    _CACHE[key] = idx
    return idx

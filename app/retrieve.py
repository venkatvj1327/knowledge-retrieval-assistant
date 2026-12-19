"""Retrieval primitives. The pipeline (app/pipeline.py) decides which ones run.

Order of operations (the access filter always runs first, so restricted chunks
can never enter the candidate pool, not even in the scores that are sorted):

  allowed_mask -> dense / BM25 scores -> top-n per retriever -> RRF fusion -> re-rank
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.config import ROLE_MAX_TIER, TIER_LEVEL
from app.index import Index, Reranker
from app.ingest import Chunk

RRF_K = 60


@dataclass
class Cand:
    i: int                      # index into Index.chunks
    chunk: Chunk
    dense: float | None = None  # cosine similarity
    bm25: float | None = None
    fused: float | None = None  # RRF score
    rerank: float | None = None # cross-encoder score

    def as_log(self) -> dict:
        r = lambda v: None if v is None else round(float(v), 4)
        return {"id": self.chunk.id, "dense": r(self.dense), "bm25": r(self.bm25),
                "fused": r(self.fused), "rerank": r(self.rerank)}


def allowed_mask(index: Index, role: str) -> np.ndarray:
    """True where the role may see the chunk. Applied before any ranking."""
    max_level = ROLE_MAX_TIER[role]
    return np.array([TIER_LEVEL[c.access_tier] <= max_level for c in index.chunks], dtype=bool)


def _top(scores: np.ndarray, mask: np.ndarray, n: int, require_positive: bool = False) -> list[int]:
    s = np.where(mask, scores, -np.inf)
    order = np.argsort(-s)
    out = []
    for i in order:
        if not np.isfinite(s[i]):
            break
        if require_positive and s[i] <= 0:
            break
        out.append(int(i))
        if len(out) == n:
            break
    return out


def dense_candidates(index: Index, query: str, mask: np.ndarray, n: int) -> list[Cand]:
    d = index.dense_scores(query)
    ids = _top(d, mask, n)
    return [Cand(i=i, chunk=index.chunks[i], dense=float(d[i])) for i in ids]


def bm25_candidates(index: Index, query: str, mask: np.ndarray, n: int) -> list[Cand]:
    b = index.bm25_scores(query)
    ids = _top(b, mask, n, require_positive=True)
    return [Cand(i=i, chunk=index.chunks[i], bm25=float(b[i])) for i in ids]


def rrf_fuse(rank_lists: list[list[int]], k: int = RRF_K) -> dict[int, float]:
    scores: dict[int, float] = {}
    for ranks in rank_lists:
        for r, i in enumerate(ranks, 1):
            scores[i] = scores.get(i, 0.0) + 1.0 / (k + r)
    return scores


def hybrid_candidates(index: Index, query: str, mask: np.ndarray, n_each: int, pool: int,
                      per_type_pool: int = 0) -> list[Cand]:
    """BM25 and dense top-n each, fused with RRF.

    per_type_pool=0 : one global pool of `pool` chunks.
    per_type_pool=k : run the same retrieval inside each source type (manual, wiki, ticket) and keep the
                      top k of each. Without this, ~25 near-duplicate tickets per error code fill the
                      pool and the authoritative manual section never reaches the re-ranker.
    """
    d = index.dense_scores(query)
    b = index.bm25_scores(query)
    chosen: dict[int, float] = {}  # chunk index -> fused score
    if not per_type_pool:
        fused = rrf_fuse([_top(d, mask, n_each), _top(b, mask, n_each, require_positive=True)])
        chosen = dict(sorted(fused.items(), key=lambda kv: -kv[1])[:pool])
    else:
        for doc_type in sorted({c.doc_type for c in index.chunks}):
            type_mask = mask & np.array([c.doc_type == doc_type for c in index.chunks], dtype=bool)
            fused = rrf_fuse([_top(d, type_mask, n_each), _top(b, type_mask, n_each, require_positive=True)])
            chosen.update(dict(sorted(fused.items(), key=lambda kv: -kv[1])[:per_type_pool]))
    return [Cand(i=i, chunk=index.chunks[i], dense=float(d[i]), bm25=float(b[i]), fused=s)
            for i, s in sorted(chosen.items(), key=lambda kv: -kv[1])]


def rerank(reranker: Reranker, query: str, cands: list[Cand]) -> list[Cand]:
    """Score every candidate with the cross-encoder; return the full list, best first."""
    if not cands:
        return []
    scores = reranker.score(query, [c.chunk.text for c in cands])
    for c, s in zip(cands, scores):
        c.rerank = float(s)
    return sorted(cands, key=lambda c: -c.rerank)

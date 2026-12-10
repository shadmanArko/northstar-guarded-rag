"""Steps 2–3 — Vector store (Qdrant) and hybrid retrieval.

* Qdrant local mode stores one point per chunk; the payload carries all chunk
  metadata so a hit can be cited without a second lookup.
* Retrieval = dense cosine search (Qdrant) fused with BM25 keyword search via
  Reciprocal Rank Fusion (RRF). BM25 rescues exact identifiers such as "429".
* The *evidence score* used for the abstention threshold is the dense cosine
  similarity, because it is bounded and calibratable; RRF only orders hits.
"""

from __future__ import annotations

import re
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import numpy as np
from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Okapi

from .embeddings import Embedder
from .models import Chunk, SearchHit

COLLECTION = "northstar_support"
_TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = set(
    "a an the and or of to in on for with is are be can i my me we our you your it this that"
    " what how do does should when where which who will would must from by at as after before"
    " if any about into not no".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class VectorIndex:
    def __init__(self, embedder: Embedder, storage_path: Path | None = None) -> None:
        self.embedder = embedder
        self.client = (
            QdrantClient(path=str(storage_path)) if storage_path else QdrantClient(":memory:")
        )
        self.chunks: list[Chunk] = []
        self._bm25: BM25Okapi | None = None

    def rebuild(self, chunks: list[Chunk]) -> None:
        """Drop and recreate the collection so no stale chunk can survive."""

        if not chunks:
            raise ValueError("Cannot index an empty corpus")
        if len({c.chunk_id for c in chunks}) != len(chunks):
            raise ValueError("Chunk IDs must be unique")
        vectors = self.embedder.encode([f"{c.title}\n{c.text}" for c in chunks])
        if not np.isfinite(vectors).all():
            raise ValueError("Embeddings contain non-finite values")
        if self.client.collection_exists(COLLECTION):
            self.client.delete_collection(COLLECTION)
        self.client.create_collection(
            COLLECTION,
            vectors_config=models.VectorParams(
                size=self.embedder.dimension, distance=models.Distance.COSINE
            ),
        )
        self.client.upsert(
            COLLECTION,
            points=[
                models.PointStruct(
                    id=str(uuid5(NAMESPACE_URL, c.chunk_id)),
                    vector=v.tolist(),
                    payload=c.model_dump(mode="json"),
                )
                for c, v in zip(chunks, vectors, strict=True)
            ],
        )
        self.chunks = chunks
        self._bm25 = BM25Okapi([tokenize(f"{c.title} {c.text}") for c in chunks])

    def close(self) -> None:
        self.client.close()

    def dense_search(self, question: str, limit: int) -> list[SearchHit]:
        vector = self.embedder.encode([question])[0].tolist()
        response = self.client.query_points(
            COLLECTION, query=vector, limit=limit, with_payload=True
        )
        return [SearchHit(**(p.payload or {}), score=float(p.score)) for p in response.points]

    def search(self, question: str, limit: int, hybrid: bool = True, rrf_k: int = 60) -> list[SearchHit]:
        """Return up to `limit` hits ordered by RRF(dense, BM25)."""

        pool = max(limit, len(self.chunks))
        dense = self.dense_search(question, pool)
        by_id = {h.chunk_id: h for h in dense}
        dense_rank = {h.chunk_id: i for i, h in enumerate(dense)}
        if not hybrid or self._bm25 is None:
            for i, h in enumerate(dense):
                h.fused_rank = i + 1
            return dense[:limit]
        bm25_scores = self._bm25.get_scores(tokenize(question))
        bm25_order = np.argsort(-bm25_scores)
        bm25_rank = {self.chunks[i].chunk_id: r for r, i in enumerate(bm25_order)}
        fused = []
        for cid, hit in by_id.items():
            idx = next(i for i, c in enumerate(self.chunks) if c.chunk_id == cid)
            hit.bm25_score = float(bm25_scores[idx])
            rrf = 1 / (rrf_k + dense_rank[cid] + 1)
            if bm25_scores[idx] > 0:
                rrf += 1 / (rrf_k + bm25_rank[cid] + 1)
            fused.append((rrf, hit))
        fused.sort(key=lambda x: (-x[0], -x[1].score))
        out = []
        for rank, (_, hit) in enumerate(fused[:limit], start=1):
            hit.fused_rank = rank
            out.append(hit)
        return out

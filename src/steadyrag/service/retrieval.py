"""Stage 9: retrieval for one question, timed step by step.

embed (bge-m3) -> Qdrant HNSW top 100 | BM25 top 100 -> RRF -> top 50 -> bge-reranker-v2-m3 -> top 5

The same pieces as stage 7's best row (hybrid RRF + rerank), with one change: the vector
search runs on Qdrant's HNSW index (M16, float16, ef 64, chosen in stage 5) instead of
exact search. stage 9's check compares the two on the held-out questions.

Decisions:
- Models run on the GPU one call at a time (a lock per model). Requests overlap
  everywhere else (Qdrant, Claude), so under load the reranker is the queue.
- RRF fusion (ranx) also runs one at a time: ranx's numba code aborts the whole process
  when two threads call it at once (found by the load test's stand-in server). BM25 is
  locked too, as bm25s makes no promise about threads; both take milliseconds.
- Point payloads hold only the passage id; titles and texts come from passages.jsonl,
  which the BM25 side needs anyway (100K passages, ~60 MB in memory).
- The index version is the collection the alias points at, read again at most every
  INDEX_VERSION_TTL_S seconds, so an alias swap reaches the answer cache within that time.
"""

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from qdrant_client import models

from steadyrag.embed import MODELS as EMBEDDING_MODELS
from steadyrag.embed import query_text, read_passages
from steadyrag.search import bm25
from steadyrag.search.hybrid import rrf
from steadyrag.search.rerank import RERANKER, passage_text, rerank_one
from steadyrag.service.cache import Cache, embedding_key
from steadyrag.service.reliability import Faults, call_with_retries

EMBEDDING_MODEL = EMBEDDING_MODELS["bge-m3"]
INDEX_VERSION_TTL_S = 10.0


@dataclass
class Retrieved:
    passages: list[dict]  # the top k: docid, title, text, rank
    timings_ms: dict = field(default_factory=dict)
    cache: dict = field(default_factory=dict)
    retries: dict = field(default_factory=dict)
    index_version: str = ""


def ms_since(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 2)


class Retriever:
    def __init__(self, encoder, reranker, bm25_index, passages: dict[str, dict], qdrant, collection: str,
                 hnsw_ef: int = 64, first_stage_depth: int = 100, rerank_depth: int = 50, k: int = 5,
                 embedding_cache: Cache | None = None, qdrant_retries: int = 3, faults: Faults | None = None):
        self.encoder, self.reranker, self.bm25 = encoder, reranker, bm25_index
        self.passages = passages
        self.texts = {d: passage_text(p) for d, p in passages.items()}
        self.qdrant, self.collection, self.hnsw_ef = qdrant, collection, hnsw_ef
        self.first_stage_depth, self.rerank_depth, self.k = first_stage_depth, rerank_depth, k
        self.embedding_cache = embedding_cache
        self.qdrant_retries = qdrant_retries
        self.faults = faults or Faults({})
        self.locks = {name: threading.Lock() for name in ["encoder", "reranker", "bm25", "fuse"]}
        self._version, self._version_at = "", -INDEX_VERSION_TTL_S

    def index_version(self) -> str:
        now = time.monotonic()
        if now - self._version_at >= INDEX_VERSION_TTL_S:
            aliases = {a.alias_name: a.collection_name for a in self.qdrant.get_aliases().aliases}
            self._version = aliases.get(self.collection, self.collection)
            self._version_at = now
        return self._version

    def embed(self, query: str, use_cache: bool) -> tuple[np.ndarray, str]:
        key = embedding_key(EMBEDDING_MODEL.key, query)
        if use_cache and self.embedding_cache is not None:
            vector = self.embedding_cache.get(key)
            if vector is not None:
                return vector, "hit"
        with self.locks["encoder"]:
            vector = self.encoder.encode([query_text(query, EMBEDDING_MODEL)], batch_size=1,
                                         normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)[0]
        vector = np.asarray(vector, dtype=np.float32)
        if use_cache and self.embedding_cache is not None:
            self.embedding_cache.put(key, vector)
            return vector, "miss"
        return vector, "off"

    def vector_search(self, vector: np.ndarray, retries: dict) -> list[str]:
        def search():
            self.faults.maybe_fail("qdrant")
            return self.qdrant.query_points(
                self.collection, query=vector.tolist(), limit=self.first_stage_depth, with_payload=["docid"],
                search_params=models.SearchParams(hnsw_ef=self.hnsw_ef),
            ).points

        points = call_with_retries(search, self.qdrant_retries, retries, "qdrant")
        return [p.payload["docid"] for p in points]

    def retrieve(self, query: str, use_cache: bool = True, k: int | None = None) -> Retrieved:
        """The top k (default self.k, at most rerank_depth) after reranking."""
        out = Retrieved(passages=[])
        out.index_version = call_with_retries(self.index_version, self.qdrant_retries, out.retries, "qdrant")

        started = time.perf_counter()
        vector, out.cache["embedding"] = self.embed(query, use_cache)
        out.timings_ms["embed"] = ms_since(started)

        started = time.perf_counter()
        vector_ids = self.vector_search(vector, out.retries)
        out.timings_ms["search"] = ms_since(started)

        started = time.perf_counter()
        with self.locks["bm25"]:
            keyword_ids = self.bm25.search([query], self.first_stage_depth)[0]
        out.timings_ms["bm25"] = ms_since(started)

        started = time.perf_counter()
        with self.locks["fuse"]:
            fused = rrf([{"q": keyword_ids}, {"q": vector_ids}], depth=self.first_stage_depth)["q"][: self.rerank_depth]
        out.timings_ms["fuse"] = ms_since(started)

        started = time.perf_counter()
        if fused:
            with self.locks["reranker"]:
                top = rerank_one(self.reranker, query, fused, self.texts)[: k or self.k]
        else:
            top = []
        out.timings_ms["rerank"] = ms_since(started)

        out.passages = [{"rank": i, "docid": d, "title": self.passages[d]["title"], "text": self.passages[d]["text"]}
                        for i, d in enumerate(top, 1)]
        return out


def load_retriever(settings, base: Path, embedding_cache: Cache | None, faults: Faults):
    """The real thing: bge-m3, the reranker, the saved BM25 index and the passages."""
    import torch

    from steadyrag.embed import load_encoder
    from steadyrag.search.rerank import load_reranker
    from steadyrag.service.config import qdrant_client

    device = settings.device or ("cuda" if torch.cuda.is_available() else "cpu")
    passages = {p["docid"]: p for p in read_passages(base / "processed" / settings.subset / "passages.jsonl")}
    retriever = Retriever(
        encoder=load_encoder(EMBEDDING_MODEL, device),
        reranker=load_reranker(RERANKER, settings.rerank_device or device),
        bm25_index=bm25.BM25Index.load(base / "indexes" / settings.subset / "bm25"),
        passages=passages,
        qdrant=qdrant_client(settings),
        collection=settings.collection,
        hnsw_ef=settings.hnsw_ef,
        first_stage_depth=settings.first_stage_depth,
        rerank_depth=settings.rerank_depth,
        k=settings.k,
        embedding_cache=embedding_cache,
        qdrant_retries=settings.qdrant_retries,
        faults=faults,
    )
    # One query before /health says ready: ranx compiles its fusion code with numba on first use
    # (about 26 s on Kaggle), which would otherwise land on the first user's request.
    retriever.retrieve("warm-up", use_cache=False)
    return retriever

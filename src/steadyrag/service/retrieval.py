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

Stage 13: when bge-m3 cannot embed a question, SteadyVec's Embedder switches to
multilingual-e5-large and its translator into bge-m3's space, so the bge-m3 index keeps
serving. The question gets e5's "query: " prefix: on the 400 tuning questions the
translated prefix vectors reached nDCG@10 0.6747 against 0.6429 without it. After a
failure bge-m3 is tried again every embed_retry_after_s seconds. Only bge-m3's own vectors
go into the embedding cache, so a translated vector never outlives the outage.

Documents (documents.py) use the same steps with their own texts and model limits, and a
token budget: without an explicit k, results are added until the budget is full.
"""

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from qdrant_client import models

from steadyrag.chunking import fill
from steadyrag.embed import MODELS as EMBEDDING_MODELS
from steadyrag.embed import query_text, read_passages
from steadyrag.search import bm25
from steadyrag.search.hybrid import rrf
from steadyrag.search.rerank import RERANKER, passage_text, rerank_one
from steadyrag.service.cache import Cache, embedding_key
from steadyrag.service.reliability import Faults, call_with_retries

EMBEDDING_MODEL = EMBEDDING_MODELS["bge-m3"]
BACKUP_MODEL = EMBEDDING_MODELS["e5-large"]
TRANSLATED = f"{BACKUP_MODEL.key} -> {EMBEDDING_MODEL.key}"
INDEX_VERSION_TTL_S = 10.0
RETURNED = ("docid", "title", "text", "pages", "picture")  # pages and picture: documents only


@dataclass
class Retrieved:
    passages: list[dict]  # the top k, or what fills the token budget: rank and RETURNED
    timings_ms: dict = field(default_factory=dict)
    cache: dict = field(default_factory=dict)
    retries: dict = field(default_factory=dict)
    index_version: str = ""
    embedded_by: str = ""  # bge-m3, or TRANSLATED during an outage


def ms_since(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 2)


class Retriever:
    def __init__(self, encoder, reranker, bm25_index, passages: dict[str, dict], qdrant, collection: str,
                 hnsw_ef: int = 64, first_stage_depth: int = 100, rerank_depth: int = 50, k: int = 5,
                 embedding_cache: Cache | None = None, qdrant_retries: int = 3, faults: Faults | None = None,
                 backup_encoder=None, translator=None, embed_retry_after_s: float = 60.0,
                 texts: dict[str, str] | None = None, budget_tokens: int | None = None):
        self.encoder, self.reranker, self.bm25 = encoder, reranker, bm25_index
        self.passages = passages
        self.texts = texts or {d: passage_text(p) for d, p in passages.items()}  # what the reranker reads
        self.budget_tokens = budget_tokens
        self.qdrant, self.collection, self.hnsw_ef = qdrant, collection, hnsw_ef
        self.first_stage_depth, self.rerank_depth, self.k = first_stage_depth, rerank_depth, k
        self.embedding_cache = embedding_cache
        self.qdrant_retries = qdrant_retries
        self.faults = faults or Faults({})
        self.locks = {name: threading.Lock() for name in ["encoder", "reranker", "bm25", "fuse"]}
        self._version, self._version_at = "", -INDEX_VERSION_TTL_S
        self.embedder = (self.steadyvec_embedder(backup_encoder, translator, embed_retry_after_s)
                         if backup_encoder is not None else None)

    def encode(self, encoder, model, texts: list[str]) -> np.ndarray:
        with self.locks["encoder"]:  # bge-m3 and e5 share the GPU
            vectors = encoder.encode([query_text(t, model) for t in texts], batch_size=len(texts),
                                     normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        return np.asarray(vectors, dtype=np.float32)

    def main_model(self, texts: list[str]) -> np.ndarray:
        self.faults.maybe_fail("embed")
        return self.encode(self.encoder, EMBEDDING_MODEL, texts)

    def steadyvec_embedder(self, backup_encoder, translator, retry_after_s: float):
        """Named after the translator's ends, so SteadyVec can check they match the two models."""
        from steadyvec import Embedder, embedding_model

        main = embedding_model(translator.target)(self.main_model)
        backup = embedding_model(translator.source)(lambda texts: self.encode(backup_encoder, BACKUP_MODEL, texts))
        return Embedder(main, backup, translator, retry_after=retry_after_s)

    def on_backup(self) -> bool:
        return self.embedder is not None and self.embedder.retry_at is not None

    def index_version(self) -> str:
        now = time.monotonic()
        if now - self._version_at >= INDEX_VERSION_TTL_S:
            aliases = {a.alias_name: a.collection_name for a in self.qdrant.get_aliases().aliases}
            self._version = aliases.get(self.collection, self.collection)
            self._version_at = now
        return self._version

    def embed(self, query: str, use_cache: bool) -> tuple[np.ndarray, str, str]:
        """The question's vector in bge-m3's space, the cache outcome and what made the vector."""
        key = embedding_key(EMBEDDING_MODEL.key, query)
        caching = use_cache and self.embedding_cache is not None
        if caching:
            vector = self.embedding_cache.get(key)
            if vector is not None:
                return vector, "hit", EMBEDDING_MODEL.key
        if self.embedder is None:
            vector, by = self.main_model([query])[0], EMBEDDING_MODEL.key
        else:
            out = self.embedder([query])
            vector, by = np.asarray(out[0], dtype=np.float32), TRANSLATED if out.translated else EMBEDDING_MODEL.key
        if not caching:
            return vector, "off", by
        if by != EMBEDDING_MODEL.key:
            return vector, "not stored", by
        self.embedding_cache.put(key, vector)
        return vector, "miss", by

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
        """The top k after reranking, at most rerank_depth. Without k: the token budget, or self.k."""
        out = Retrieved(passages=[])
        out.index_version = call_with_retries(self.index_version, self.qdrant_retries, out.retries, "qdrant")

        started = time.perf_counter()
        vector, out.cache["embedding"], out.embedded_by = self.embed(query, use_cache)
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
                ranked = rerank_one(self.reranker, query, fused, self.texts)
        else:
            ranked = []
        out.timings_ms["rerank"] = ms_since(started)

        found = [self.passages[d] for d in ranked]
        if k is None and self.budget_tokens:
            found = fill(found, self.budget_tokens)
        else:
            found = found[: k or self.k]
        out.passages = [{"rank": i, **{key: p[key] for key in RETURNED if key in p}} for i, p in enumerate(found, 1)]
        return out


def load_retriever(settings, base: Path, embedding_cache: Cache | None, faults: Faults):
    """The real thing: bge-m3, the reranker, the saved BM25 index and the passages or chunks."""
    import torch

    from steadyrag.embed import load_encoder
    from steadyrag.search.rerank import load_reranker
    from steadyrag.service.config import qdrant_client

    device = settings.device or ("cuda" if torch.cuda.is_available() else "cpu")
    main_model, reranker_model, corpus = EMBEDDING_MODEL, RERANKER, {}
    if settings.kind == "documents":
        from steadyrag.search.pages import CROSS_ENCODER, EMBEDDER
        from steadyrag.service import documents

        main_model, reranker_model = EMBEDDER, CROSS_ENCODER
        passages = documents.load_chunks(base, settings.subset)
        corpus = {"texts": {d: p["text"] for d, p in passages.items()}, "budget_tokens": documents.BUDGET}
    else:
        passages = {p["docid"]: p for p in read_passages(base / "processed" / settings.subset / "passages.jsonl")}
    backup_encoder = translator = None
    if settings.backup_embedding:
        from steadyrag.outage import load_translator

        backup_encoder, translator = load_encoder(BACKUP_MODEL, device), load_translator()
    retriever = Retriever(
        encoder=load_encoder(main_model, device),
        reranker=load_reranker(reranker_model, settings.rerank_device or device),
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
        backup_encoder=backup_encoder,
        translator=translator,
        embed_retry_after_s=settings.embed_retry_after_s,
        **corpus,
    )
    # One query before /health says ready: ranx compiles its fusion code with numba on first use
    # (about 26 s on Kaggle), which would otherwise land on the first user's request.
    retriever.retrieve("warm-up", use_cache=False)
    if retriever.embedder is not None:
        retriever.embedder.call_backup(["warm-up"])  # loads the translator's ONNX session now, not mid-outage
    return retriever

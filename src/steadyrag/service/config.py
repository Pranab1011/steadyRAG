"""Service settings, all read from environment variables so any host can configure them.

| Variable | Default | Meaning |
|---|---|---|
| STEADYRAG_DATA_DIR | repo data/ | where passages, the BM25 index and results live |
| STEADYRAG_KIND | passages | documents serves phase 1's PDF chunks (documents.py), with the defaults in DOCUMENTS |
| STEADYRAG_DATASET, STEADYRAG_SUBSET | miracl-en, subset-100k-sib10-seed0 | which corpus |
| STEADYRAG_QDRANT_URL | – | a Qdrant server, e.g. http://localhost:6333 or a Qdrant Cloud URL |
| QDRANT_API_KEY | – | its API key (Qdrant Cloud) |
| STEADYRAG_QDRANT_PATH | – | an embedded local Qdrant folder, used when no URL is set |
| STEADYRAG_COLLECTION | passages | the collection alias that reindex.py points at the live index |
| STEADYRAG_DEVICE, STEADYRAG_RERANK_DEVICE | best available | cuda, mps or cpu for bge-m3 and the reranker |
| STEADYRAG_MODEL | claude-haiku-5-5 | the model that rewrites follow-ups and answers |
| STEADYRAG_LLM | 1 | 0 runs without Claude: /search works, /chat says it is off |
| ANTHROPIC_API_KEY | – | Claude credential, read by the anthropic SDK |
| STEADYRAG_KEYS_FILE | – | hashed API keys of the users (keys.py); without it nobody is let in |
| STEADYRAG_TRACES | results/<subset>/traces.jsonl | where traces go when DATABASE_URL is unset |
| DATABASE_URL | – | Postgres (e.g. Supabase) connection string; traces go there instead |
| STEADYRAG_CACHE | 1 | 0 turns the embedding and answer caches off |
| STEADYRAG_RATE_LIMIT | 30 | requests per user per minute |
| STEADYRAG_ADMIN_KEY | – | enables POST /admin/cache/clear for whoever sends it |
| STEADYRAG_FAULTS | – | injected failures for tests, e.g. "qdrant:0.3,llm:0.2" or "embed:1" (bge-m3 down) |
| STEADYRAG_BACKUP_EMBEDDING | 1 | 0 turns off the SteadyVec fallback (e5 + translator) for a bge-m3 outage |
| STEADYRAG_EMBED_RETRY_S | 60 | after bge-m3 fails, seconds on the backup before bge-m3 is tried again |
"""

import os
from dataclasses import dataclass, field
from pathlib import Path

from steadyrag.answer import EFFORT, MODEL


def _env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name, "").strip()
    return value or default


KINDS = ("passages", "documents")
DOCUMENTS = {"dataset": "ohr-bench", "subset": "stored-docling-fixed512-64-pictures", "collection": "documents"}


@dataclass(frozen=True)
class Settings:
    kind: str = "passages"
    dataset: str = "miracl-en"
    subset: str = "subset-100k-sib10-seed0"
    qdrant_url: str | None = None
    qdrant_api_key: str | None = None
    qdrant_path: str | None = None
    collection: str = "passages"
    hnsw_ef: int = 64  # stage 5: the smallest ef with overlap@10 >= 0.99 for M16
    device: str | None = None
    rerank_device: str | None = None
    model: str = MODEL
    llm: bool = True
    effort: str = EFFORT
    first_stage_depth: int = 100  # BM25 and bge-m3 lists fused, as in stages 4 and 7
    rerank_depth: int = 50
    k: int = 5
    history_turns: int = 3
    keys_file: str | None = None
    traces_path: str | None = None
    database_url: str | None = None
    cache: bool = True
    cache_ttl_s: int = 24 * 3600
    cache_size: int = 10_000
    rate_limit_per_min: int = 30
    admin_key: str | None = None
    llm_timeout_s: float = 60.0
    llm_retries: int = 2
    qdrant_timeout_s: int = 5
    qdrant_retries: int = 3
    faults: dict = field(default_factory=dict)
    backup_embedding: bool = True
    embed_retry_after_s: float = 60.0

    @classmethod
    def from_env(cls) -> "Settings":
        kind = _env("STEADYRAG_KIND", cls.kind)
        if kind not in KINDS:
            raise ValueError(f"STEADYRAG_KIND is {kind}, not one of {KINDS}")
        corpus = DOCUMENTS if kind == "documents" else {k: getattr(cls, k) for k in DOCUMENTS}
        return cls(
            kind=kind,
            dataset=_env("STEADYRAG_DATASET", corpus["dataset"]),
            subset=_env("STEADYRAG_SUBSET", corpus["subset"]),
            qdrant_url=_env("STEADYRAG_QDRANT_URL"),
            qdrant_api_key=_env("QDRANT_API_KEY"),
            qdrant_path=_env("STEADYRAG_QDRANT_PATH"),
            collection=_env("STEADYRAG_COLLECTION", corpus["collection"]),
            hnsw_ef=int(_env("STEADYRAG_HNSW_EF", str(cls.hnsw_ef))),
            device=_env("STEADYRAG_DEVICE"),
            rerank_device=_env("STEADYRAG_RERANK_DEVICE"),
            model=_env("STEADYRAG_MODEL", cls.model),
            llm=_env("STEADYRAG_LLM", "1") != "0",
            effort=_env("STEADYRAG_EFFORT", cls.effort),
            history_turns=int(_env("STEADYRAG_HISTORY_TURNS", str(cls.history_turns))),
            keys_file=_env("STEADYRAG_KEYS_FILE"),
            traces_path=_env("STEADYRAG_TRACES"),
            database_url=_env("DATABASE_URL"),
            cache=_env("STEADYRAG_CACHE", "1") != "0",
            rate_limit_per_min=int(_env("STEADYRAG_RATE_LIMIT", str(cls.rate_limit_per_min))),
            admin_key=_env("STEADYRAG_ADMIN_KEY"),
            llm_timeout_s=float(_env("STEADYRAG_LLM_TIMEOUT_S", str(cls.llm_timeout_s))),
            llm_retries=int(_env("STEADYRAG_LLM_RETRIES", str(cls.llm_retries))),
            qdrant_timeout_s=int(_env("STEADYRAG_QDRANT_TIMEOUT_S", str(cls.qdrant_timeout_s))),
            qdrant_retries=int(_env("STEADYRAG_QDRANT_RETRIES", str(cls.qdrant_retries))),
            faults=parse_faults(_env("STEADYRAG_FAULTS", "")),
            backup_embedding=_env("STEADYRAG_BACKUP_EMBEDDING", "1") != "0",
            embed_retry_after_s=float(_env("STEADYRAG_EMBED_RETRY_S", str(cls.embed_retry_after_s))),
        )

    def traces_file(self, base: Path) -> Path:
        return Path(self.traces_path) if self.traces_path else base / "results" / self.subset / "traces.jsonl"


def parse_faults(spec: str) -> dict[str, float]:
    """"qdrant:0.3,llm:0.2" -> {"qdrant": 0.3, "llm": 0.2}."""
    out = {}
    for part in filter(None, (p.strip() for p in spec.split(","))):
        name, _, rate = part.partition(":")
        out[name.strip()] = float(rate)
    return out


def qdrant_client(settings: Settings):
    from qdrant_client import QdrantClient

    if settings.qdrant_url:
        return QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key, timeout=settings.qdrant_timeout_s)
    if settings.qdrant_path:
        return QdrantClient(path=settings.qdrant_path)
    raise ValueError("set STEADYRAG_QDRANT_URL (a server) or STEADYRAG_QDRANT_PATH (a local folder)")

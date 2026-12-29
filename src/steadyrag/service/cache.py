"""Stage 11: caches for question embeddings and answers.

Decisions:
- Both caches are cachetools TTL caches in this process: at most `size` entries, each
  kept `ttl` seconds (24 h), least recently used dropped first. One server only; several
  would share Redis instead.
- Questions are normalised before they become keys: Unicode NFKC, lowercase, runs of
  spaces collapsed, trailing ?!. dropped. "Who wrote Emma?" and "who wrote emma" share an
  entry; anything that changes a word does not.
- Embedding key: model + normalised question. The vector of a normalised question is used
  for the raw one; bge-m3 vectors barely change with case and a trailing "?".
- Answer key: normalised standalone question + index version + answering model. A new
  index (reindex.py swaps the alias to a new collection) or a new model starts afresh,
  so no answer outlives the passages it cites.
- A hit is counted only when the entry exists; turning the cache off (STEADYRAG_CACHE=0
  or use_cache=false in a request) neither reads nor writes it.
"""

import re
import threading
import unicodedata

from cachetools import TTLCache


def normalise(question: str) -> str:
    text = unicodedata.normalize("NFKC", question).lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text.rstrip("?!. ").strip()


class Cache:
    def __init__(self, size: int, ttl_s: float, timer=None):
        kwargs = {"timer": timer} if timer else {}
        self.store = TTLCache(maxsize=size, ttl=ttl_s, **kwargs)
        self.lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key):
        with self.lock:
            value = self.store.get(key)
            if value is None:
                self.misses += 1
            else:
                self.hits += 1
            return value

    def put(self, key, value) -> None:
        with self.lock:
            self.store[key] = value

    def clear(self) -> None:
        with self.lock:
            self.store.clear()
            self.hits = self.misses = 0

    def stats(self) -> dict:
        with self.lock:
            return {"entries": len(self.store), "hits": self.hits, "misses": self.misses}


def embedding_key(model: str, question: str) -> tuple:
    return (model, normalise(question))


def answer_key(question: str, index_version: str, model: str) -> tuple:
    return (normalise(question), index_version, model)

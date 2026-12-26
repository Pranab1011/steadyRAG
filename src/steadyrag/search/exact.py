"""Exact (brute-force) vector search: score every passage, keep the top k.

It is the reference that approximate indexes like HNSW are measured against.
Vectors must be normalised, so the dot product is cosine similarity.
"""

import numpy as np


def exact_search(
    query_vectors: np.ndarray,
    passage_vectors: np.ndarray,
    query_ids: list[str],
    passage_ids: list[str],
    k: int = 100,
    chunk_size: int = 256,
) -> dict[str, list[str]]:
    """Return {query_id: top-k passage IDs, best first}."""
    if len(query_ids) != len(query_vectors) or len(passage_ids) != len(passage_vectors):
        raise ValueError("ids and vectors differ in length")
    k = min(k, len(passage_ids))
    run = {}
    for start in range(0, len(query_vectors), chunk_size):
        scores = query_vectors[start : start + chunk_size] @ passage_vectors.T
        top = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        for row, candidates in enumerate(top):
            ranked = candidates[np.argsort(-scores[row, candidates], kind="stable")]
            run[query_ids[start + row]] = [passage_ids[i] for i in ranked]
    return run

"""Tests for exact vector search."""

import numpy as np
import pytest

from steadyrag.search.exact import exact_search


def unit(rows):
    a = np.array(rows, dtype=np.float32)
    return a / np.linalg.norm(a, axis=1, keepdims=True)


PASSAGES = unit([[1, 0], [0.9, 0.1], [0, 1], [-1, 0]])
PASSAGE_IDS = ["east", "east-ish", "north", "west"]


def test_ranks_passages_by_cosine_similarity():
    run = exact_search(unit([[1, 0]]), PASSAGES, ["q"], PASSAGE_IDS, k=4)
    assert run["q"] == ["east", "east-ish", "north", "west"]


def test_keeps_only_top_k():
    run = exact_search(unit([[0, 1]]), PASSAGES, ["q"], PASSAGE_IDS, k=2)
    assert run["q"] == ["north", "east-ish"]


def test_k_larger_than_corpus_returns_everything():
    run = exact_search(unit([[1, 0]]), PASSAGES, ["q"], PASSAGE_IDS, k=50)
    assert len(run["q"]) == 4


def test_chunking_does_not_change_results():
    rng = np.random.default_rng(0)
    passages = unit(rng.standard_normal((500, 16)))
    queries = unit(rng.standard_normal((37, 16)))
    pids = [f"p{i}" for i in range(500)]
    qids = [f"q{i}" for i in range(37)]
    assert exact_search(queries, passages, qids, pids, k=10, chunk_size=5) == exact_search(
        queries, passages, qids, pids, k=10, chunk_size=1000
    )


def test_mismatched_ids_raise():
    with pytest.raises(ValueError, match="differ in length"):
        exact_search(unit([[1, 0]]), PASSAGES, ["q"], PASSAGE_IDS[:3])

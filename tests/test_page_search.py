"""Tests for phase 1's search, with stand-ins for the embedder and the reranker."""

import pytest

from steadyrag.search import pages
from fakes import HashEncoder, OverlapReranker

CHUNKS = [
    {"docid": "a#0/0", "pages": ["a#0"], "text": "Verizon total revenue 2021"},
    {"docid": "a#0/1", "pages": ["a#0"], "text": "Verizon wireless revenue"},
    {"docid": "b#4/0", "pages": ["b#4"], "text": "rabbit hutch cutting list"},
]
QUESTIONS = [
    {"id": "q1", "question": "Verizon total revenue 2021", "type": "table", "pages": ["a#0"], "split": "tune"},
    {"id": "q2", "question": "rabbit hutch cutting list", "type": "text", "pages": ["b#4"], "split": "heldout"},
]


@pytest.fixture
def encoder(monkeypatch):
    fake = HashEncoder()
    monkeypatch.setattr(pages, "load_encoder", lambda model, device: fake)
    monkeypatch.setattr(pages, "load_reranker", lambda model, device: OverlapReranker())
    return fake


def test_every_method_finds_the_right_page(encoder, tmp_path):
    result = pages.gpu_search(CHUNKS, QUESTIONS, pages.bm25_search(CHUNKS, QUESTIONS), tmp_path)
    scores = pages.score(result["runs"], CHUNKS, QUESTIONS)
    assert list(scores) == ["bm25", "bge-m3", "hybrid", "hybrid + rerank"]
    for by_split in scores.values():
        assert by_split["tune"]["table"]["mrr@10"] == by_split["heldout"]["text"]["mrr@10"] == 1


def test_chunk_vectors_are_embedded_once(encoder, tmp_path):
    bm25_run = pages.bm25_search(CHUNKS, QUESTIONS)
    first = pages.gpu_search(CHUNKS, QUESTIONS, bm25_run, tmp_path)
    second = pages.gpu_search(CHUNKS, QUESTIONS, bm25_run, tmp_path)
    assert encoder.calls == 3  # chunks once, questions twice
    assert first["runs"] == second["runs"]

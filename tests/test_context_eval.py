"""Tests for scoring the text the answering model would read."""

import pytest

from steadyrag import chunking
from steadyrag.eval.context import evidence_found, fill, near_together, small_to_big

QUESTION = {"id": "q", "pages": ["d#0"], "evidence": ["Revenue was 320 million in Ohio"]}


def piece(docid, text, **extra):
    return {"docid": docid, "pages": [docid.split("/")[0]], "text": text, **extra}


@pytest.fixture(autouse=True)
def words_as_tokens(monkeypatch):
    monkeypatch.setattr(chunking, "_cached_count", lambda text: len(text.split()))
    monkeypatch.setattr(chunking, "cut_to", lambda text, n: " ".join(text.split()[:n]))


def test_fill_stops_at_the_budget_and_cuts_the_last_piece():
    out = fill([piece("d#0/0", "a b c"), piece("d#0/1", "d e f"), piece("d#0/2", "g")], 5)
    assert [p["text"] for p in out] == ["a b c", "d e"]


def test_evidence_counts_only_on_the_right_page():
    assert evidence_found(QUESTION, [piece("d#0/0", "Our revenue was 320 million in Ohio.")])
    assert not evidence_found(QUESTION, [piece("x#0/0", "Our revenue was 320 million in Ohio.")])


def test_evidence_split_over_two_retrieved_chunks_is_found_in_page_order():
    halves = [piece("d#0/1", "million in Ohio"), piece("d#0/0", "Revenue was 320")]
    assert evidence_found(QUESTION, halves)
    assert not evidence_found(QUESTION, halves[:1])


def test_every_piece_of_evidence_is_needed():
    both = {**QUESTION, "pages": ["d#0", "d#1"], "evidence": ["Revenue was 320", "Costs fell 12"]}
    assert not evidence_found(both, [piece("d#0/0", "Revenue was 320")])
    assert evidence_found(both, [piece("d#1/0", "Costs fell 12"), piece("d#0/0", "Revenue was 320")])


def test_scattered_words_do_not_match():
    wanted, filler = ["alpha", "beta"], ["x"] * 60
    assert near_together(wanted, ["x", "alpha", "x", "beta"])
    assert not near_together(wanted, ["alpha", *filler, "beta"])
    assert near_together(wanted, ["alpha", *filler, "beta", "x", "alpha"])


def test_small_to_big_gives_each_page_once_and_keeps_pictures():
    chunks = {c["docid"]: c for c in [piece("d#0/0", "a"), piece("d#0/1", "b"), piece("d#0/picture-0", "chart", picture="f.png")]}
    out = small_to_big(["d#0/1", "d#0/picture-0", "d#0/0"], chunks, {"d#0": "a b"})
    assert [p["text"] for p in out] == ["a b", "chart"]

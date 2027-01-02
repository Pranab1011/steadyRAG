"""Tests for BM25 search and RRF fusion."""

import pytest

from steadyrag.eval.retrieval import to_ranx_run
from steadyrag.search import hybrid
from steadyrag.search.bm25 import BM25Index, is_current
from steadyrag.search.hybrid import rrf

PASSAGES = [
    {"docid": "1#0", "title": "Pride and Prejudice", "text": "An 1813 novel by Jane Austen."},
    {"docid": "1#1", "title": "Pride and Prejudice", "text": "A 2005 film directed by Joe Wright."},
    {"docid": "2#0", "title": "Iceland", "text": "An island country in the North Atlantic."},
    {"docid": "3#0", "title": "Novel", "text": "Novels are long works of fiction."},
]


@pytest.fixture(scope="module")
def index():
    return BM25Index.build(PASSAGES)


def test_bm25_ranks_the_keyword_match_first(index):
    assert index.search(["Who wrote the novel published in 1813?"])[0][0] == "1#0"


def test_bm25_stemming_matches_plural_to_singular(index):
    assert "3#0" in index.search(["novel"])[0]
    assert "1#0" in index.search(["novels"])[0]


def test_bm25_drops_passages_that_share_no_word(index):
    assert index.search(["Iceland"])[0] == ["2#0"]
    assert index.search(["xylophone zebra"])[0] == []


def test_bm25_save_load_round_trip(index, tmp_path):
    index.save(tmp_path, {"passages_sha256": "abc"})
    loaded = BM25Index.load(tmp_path)
    question = ["Jane Austen novel"]
    assert loaded.search(question) == index.search(question)
    assert is_current(tmp_path, "abc")
    assert not is_current(tmp_path, "other")


def test_rrf_matches_the_formula():
    # x: rank 1 in a only -> 1/61; y: rank 2 in a, rank 1 in b -> 1/62 + 1/61; w: rank 2 in b -> 1/62
    fused = rrf([{"q": ["x", "y"]}, {"q": ["y", "w"]}])
    assert fused["q"] == ["y", "x", "w"]


def test_rrf_cuts_each_list_to_depth():
    fused = rrf([{"q": ["a", "b", "c"]}, {"q": ["d"]}], depth=2)
    assert "c" not in fused["q"]


def test_rrf_breaks_ties_by_passage_id():
    # b and a are both rank 1 in one list each: equal scores, so ID order decides
    assert rrf([{"q": ["b"]}, {"q": ["a"]}])["q"] == ["a", "b"]


def test_rrf_gives_ranx_ids_of_one_length(monkeypatch):
    # numba compiles again for every new length, which stalls a live question for seconds
    lengths = set()
    monkeypatch.setattr(hybrid, "to_ranx_run", lambda run, name: lengths.update(
        len(doc) for ranked in run.values() for doc in ranked) or to_ranx_run(run, name))
    fused = rrf([{"q": ["a long file name.pdf#12", "b"]}, {"q": ["b", "c#3"]}])
    assert fused["q"] == ["b", "a long file name.pdf#12", "c#3"]
    assert len(lengths) == 1


def test_rrf_handles_a_question_missing_from_one_run():
    fused = rrf([{"q1": ["a"], "q2": ["b"]}, {"q1": ["a"]}])
    assert fused == {"q1": ["a"], "q2": ["b"]}


def test_rrf_of_one_question_with_an_empty_list_keeps_the_other_list():
    # A service fuses one question at a time; BM25 finds nothing when no word matches.
    assert rrf([{"q": []}, {"q": ["b", "a"]}]) == {"q": ["b", "a"]}
    assert rrf([{"q": []}, {"q": []}]) == {"q": []}

"""Tests for page-level scoring."""

import pytest

from steadyrag.eval.pages import evaluate_by_type, rank_pages

QUESTIONS = [
    {"id": "q1", "type": "chart", "pages": ["d#1"]},
    {"id": "q2", "type": "text", "pages": ["d#2", "d#3"]},
]


def test_page_takes_the_place_of_its_best_chunk():
    pages_of = {"c1": ["d#1"], "c2": ["d#2"], "c3": ["d#1"], "c4": ["d#2", "d#3"]}
    assert rank_pages(["c2", "c1", "c3", "c4"], pages_of) == ["d#2", "d#1", "d#3"]


def test_perfect_run_scores_one_everywhere():
    report = evaluate_by_type({q["id"]: q["pages"] for q in QUESTIONS}, QUESTIONS)
    assert set(report) == {"all", "chart", "text"}
    for scores in report.values():
        assert [scores[m] for m in ("hit_rate@5", "recall@5", "mrr@10")] == pytest.approx([1, 1, 1])


def test_half_the_evidence_is_a_hit_but_half_recall():
    report = evaluate_by_type({"q2": ["x#0", "d#3"]}, QUESTIONS)
    assert report["text"] == pytest.approx({"n": 1, "hit_rate@5": 1, "recall@5": 0.5, "mrr@10": 0.5})
    assert report["all"]["hit_rate@5"] == pytest.approx(0.5)  # q1 got nothing and counts as a miss


def test_sixth_page_is_too_late():
    ranked = [f"x#{i}" for i in range(5)] + ["d#1"]
    assert evaluate_by_type({"q1": ranked}, QUESTIONS)["chart"]["hit_rate@5"] == 0

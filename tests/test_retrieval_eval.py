"""Tests for the ranx-based evaluation and the decisions it adds on top of ranx."""

import pytest

from steadyrag.eval.retrieval import evaluate_run

QRELS = {"q1": {"a": 1, "b": 1, "x": 0}, "q2": {"c": 1}}


def test_hand_worked_ndcg_examples():
    # ranks 1 and 3 -> 0.9197; ranks 2 and 5 -> 0.6241 (worked out in the lesson)
    assert evaluate_run({"q": ["a", "x", "b"]}, {"q": {"a": 1, "b": 1}}, ["ndcg@10"])["ndcg@10"] == pytest.approx(0.9197, abs=1e-4)
    assert evaluate_run({"q": ["x", "a", "y", "z", "b"]}, {"q": {"a": 1, "b": 1}}, ["ndcg@10"])["ndcg@10"] == pytest.approx(0.6241, abs=1e-4)


def test_order_of_the_ranked_list_is_kept():
    # Scores n..1 come from list position, so the relevant passage at rank 3 gives MRR 1/3.
    assert evaluate_run({"q2": ["x", "y", "c"]}, {"q2": {"c": 1}}, ["mrr@10"])["mrr@10"] == pytest.approx(1 / 3)


def test_question_missing_from_run_scores_zero():
    # q2 got no results; ranx alone would raise, we count it as 0.
    scores = evaluate_run({"q1": ["a", "b"]}, QRELS, ["recall@5"])
    assert scores["recall@5"] == pytest.approx(0.5)


@pytest.mark.parametrize("run", [{}, {"q1": [], "q2": []}])
def test_run_with_no_results_at_all_scores_zero(run):
    assert evaluate_run(run, QRELS, ["recall@5", "mrr@10"]) == {"recall@5": 0.0, "mrr@10": 0.0}


def test_judged_not_relevant_counts_as_a_miss():
    scores = evaluate_run({"q1": ["x"], "q2": ["c"]}, QRELS, ["hit_rate@5"])
    assert scores["hit_rate@5"] == pytest.approx(0.5)


def test_repeated_ids_raise():
    with pytest.raises(ValueError, match="repeated"):
        evaluate_run({"q1": ["a", "a"]}, QRELS)


def test_default_metrics_are_all_returned():
    scores = evaluate_run({"q1": ["a", "b"], "q2": ["c"]}, QRELS)
    assert set(scores) == {"recall@5", "recall@50", "hit_rate@5", "mrr@10", "ndcg@10"}
    assert all(v == pytest.approx(1.0) for v in scores.values())

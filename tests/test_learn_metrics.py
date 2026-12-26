"""Tests for the hand-written metrics in learn/. Expected values are worked out by hand,
and the last test checks every metric against ranx on the real labels."""

import random

import pytest

from steadyrag.datasets import dataset_dir, load_manifest
from steadyrag.datasets.qrels import load_qrels, relevant_ids
from steadyrag.eval.retrieval import evaluate_run
from learn.metrics import (
    hit_rate_at_k,
    mean_over_questions,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
)

REL2 = {"a", "b"}


# --- nDCG: the two examples worked through in the lesson ---

def test_ndcg_relevant_at_ranks_1_and_3():
    # DCG = 1/log2(2) + 1/log2(4) = 1 + 0.5 = 1.5; ideal = 1 + 1/log2(3) = 1.6309
    assert ndcg_at_k(["a", "x", "b", "y"], REL2, 10) == pytest.approx(0.9197, abs=1e-4)


def test_ndcg_relevant_at_ranks_2_and_5():
    # DCG = 0.6309 + 0.3869 = 1.0178; / 1.6309
    assert ndcg_at_k(["x", "a", "y", "z", "b"], REL2, 10) == pytest.approx(0.6241, abs=1e-4)


def test_ndcg_perfect_is_one_even_with_more_relevant_than_k():
    # 12 relevant, all ranked first: the ideal also has only 10 slots, so the ratio is 1.
    relevant = {f"r{i}" for i in range(12)}
    assert ndcg_at_k(sorted(relevant), relevant, 10) == pytest.approx(1.0)


def test_ndcg_ignores_order_among_relevant():
    assert ndcg_at_k(["b", "a"], REL2, 10) == ndcg_at_k(["a", "b"], REL2, 10)


def test_ndcg_relevant_below_cutoff_earns_nothing():
    ranked = [f"x{i}" for i in range(10)] + ["a", "b"]
    assert ndcg_at_k(ranked, REL2, 10) == 0.0


# --- recall ---

def test_recall_counts_share_of_relevant_found():
    # 3 relevant, 2 of them in the top 5
    assert recall_at_k(["a", "x", "b", "y", "z", "c"], {"a", "b", "c"}, 5) == pytest.approx(2 / 3)


def test_recall_perfect_is_capped_when_more_relevant_than_k():
    relevant = {f"r{i}" for i in range(12)}
    assert recall_at_k(sorted(relevant), relevant, 5) == pytest.approx(5 / 12)


def test_recall_with_fewer_results_than_k():
    # Only 2 results returned; the 3 empty slots count as misses, not as excused.
    assert recall_at_k(["a", "x"], {"a", "b"}, 5) == 0.5


def test_recall_with_no_results_is_zero():
    assert recall_at_k([], REL2, 5) == 0.0


# --- hit rate and MRR ---

def test_hit_rate_needs_only_one():
    assert hit_rate_at_k(["x", "y", "a"], {"a", "b", "c"}, 5) == 1.0
    assert hit_rate_at_k(["x", "y", "z"], {"a"}, 5) == 0.0


def test_mrr_uses_first_relevant_rank():
    # first relevant at rank 3 -> 1/3; the later one at rank 4 does not matter
    assert mrr_at_k(["x", "y", "a", "b"], REL2, 10) == pytest.approx(1 / 3)


def test_mrr_zero_when_first_relevant_is_past_k():
    assert mrr_at_k(["x", "y", "a"], REL2, 2) == 0.0


# --- the decisions: bad input is an error, not a silent score ---

@pytest.mark.parametrize("metric", [recall_at_k, hit_rate_at_k, mrr_at_k, ndcg_at_k])
def test_repeated_ids_raise(metric):
    # Counting "a" twice would push recall to 1.0 with only one relevant passage found.
    with pytest.raises(ValueError, match="repeated"):
        metric(["a", "a", "x"], REL2, 5)


@pytest.mark.parametrize("metric", [recall_at_k, hit_rate_at_k, mrr_at_k, ndcg_at_k])
def test_empty_relevant_raises(metric):
    with pytest.raises(ValueError, match="relevant is empty"):
        metric(["a"], set(), 5)


@pytest.mark.parametrize("metric", [recall_at_k, hit_rate_at_k, mrr_at_k, ndcg_at_k])
def test_k_must_be_positive(metric):
    with pytest.raises(ValueError, match="k must be"):
        metric(["a"], REL2, 0)


# --- averaging over questions ---

def test_mean_counts_missing_questions_as_zero():
    relevant = {"q1": {"a"}, "q2": {"b"}}
    run = {"q1": ["a"]}  # q2 got no results, e.g. a timeout
    assert mean_over_questions(recall_at_k, run, relevant, 5) == 0.5


# --- cross-check against the real labels, if they are downloaded ---

def _miracl_dev_qrels():
    entry = load_manifest("miracl-en")["files"]["qrels-dev"]
    path = dataset_dir("miracl-en") / entry["path"]
    if not path.exists():
        pytest.skip("MIRACL dev labels not downloaded")
    return load_qrels(path)


def test_perfect_search_on_miracl_dev_matches_measured_ceiling():
    relevant = relevant_ids(_miracl_dev_qrels())
    perfect_run = {q: sorted(docs) for q, docs in relevant.items()}
    assert len(relevant) == 799
    assert mean_over_questions(recall_at_k, perfect_run, relevant, 5) == pytest.approx(0.9664, abs=1e-4)
    assert mean_over_questions(ndcg_at_k, perfect_run, relevant, 10) == pytest.approx(1.0)
    assert mean_over_questions(mrr_at_k, perfect_run, relevant, 10) == pytest.approx(1.0)


def test_matches_ranx_on_an_imperfect_run_over_miracl_dev():
    # A shuffled mix of each question's judged passages and unjudged filler, so relevant
    # passages land at all sorts of ranks. Both implementations must agree on every metric.
    qrels = _miracl_dev_qrels()
    relevant = relevant_ids(qrels)
    rng = random.Random(0)
    run = {}
    for q, judged in qrels.items():
        ranked = list(judged) + [f"filler-{q}-{i}" for i in range(20)]
        rng.shuffle(ranked)
        run[q] = ranked
    ours = {
        "recall@5": mean_over_questions(recall_at_k, run, relevant, 5),
        "recall@50": mean_over_questions(recall_at_k, run, relevant, 50),
        "hit_rate@5": mean_over_questions(hit_rate_at_k, run, relevant, 5),
        "mrr@10": mean_over_questions(mrr_at_k, run, relevant, 10),
        "ndcg@10": mean_over_questions(ndcg_at_k, run, relevant, 10),
    }
    theirs = evaluate_run(run, qrels, list(ours))
    for metric, value in ours.items():
        assert value == pytest.approx(theirs[metric], abs=1e-9), metric
    assert 0.1 < ours["ndcg@10"] < 0.9  # the run really is imperfect

"""Tests for the subset builder on a small synthetic corpus."""

from collections import Counter

import pytest

from steadyrag.datasets.subset import build_subset, split_docid


# 50 articles of 30 passages each
CORPUS = [
    {"docid": f"{a}#{n}", "title": f"Article {a}", "text": f"text {a} {n}"}
    for a in range(50)
    for n in range(30)
]


RELEVANT = {"3#10", "7#0"}
LABELLED = RELEVANT | {"3#11", "9#4"}  # 3#11 judged not relevant, 9#4 from a non-answer article


def build(**overrides):
    args = dict(labelled=LABELLED, relevant=RELEVANT, size=200, siblings=4, seed=0)
    args.update(overrides)
    return build_subset(CORPUS, **args)


def test_every_labelled_passage_is_kept():
    subset, stats = build()
    labelled = {p["docid"] for p in subset if p["source"] == "labelled"}
    assert labelled == LABELLED
    assert stats["labelled_missing_from_corpus"] == []


def test_siblings_are_the_nearest_unlabelled_passages():
    subset, _ = build()
    siblings = {p["docid"] for p in subset if p["source"] == "sibling"}
    # article 3: answer at 10, 11 is labelled already -> 9 (distance 1), 8 and 12 (2),
    # then 7 and 13 tie at 3 and the lower number wins -> 7
    # article 7: answer at 0 -> nearest are 1, 2, 3, 4
    assert siblings == {"3#9", "3#12", "3#8", "3#7", "7#1", "7#2", "7#3", "7#4"}


def test_sibling_ties_go_to_the_lower_passage_number():
    # distance 1 (9, 11) then distance 2 (8, 12): a cap of 3 must take 8, not 12
    subset, _ = build_subset(CORPUS, {"3#10"}, {"3#10"}, size=50, siblings=3, seed=0)
    assert {p["docid"] for p in subset if p["source"] == "sibling"} == {"3#9", "3#11", "3#8"}


def test_random_fill_skips_answer_articles_and_reaches_size():
    subset, stats = build()
    random_part = [p for p in subset if p["source"] == "random"]
    assert len(subset) == 200
    assert all(split_docid(p["docid"])[0] not in {"3", "7"} for p in random_part)
    assert stats["random"] == 200 - len(LABELLED) - 8


def test_no_passage_appears_twice():
    subset, _ = build()
    assert max(Counter(p["docid"] for p in subset).values()) == 1


def test_same_seed_same_subset_and_different_seed_differs():
    def ids(seed):
        return [p["docid"] for p in build(seed=seed)[0]]

    assert ids(0) == ids(0)
    assert ids(0) != ids(1)


def test_random_fill_is_spread_across_the_corpus():
    # 1,500-passage corpus, 4 + 8 fixed, ~1,200 random: every non-answer article should appear
    subset, _ = build(size=1200)
    articles = {split_docid(p["docid"])[0] for p in subset if p["source"] == "random"}
    assert len(articles) == 48


def test_size_too_small_for_labelled_and_siblings_raises():
    with pytest.raises(ValueError, match="smaller than labelled"):
        build(size=5)


def test_output_is_sorted_by_article_then_passage():
    subset, _ = build()
    keys = [split_docid(p["docid"]) for p in subset]
    assert keys == sorted(keys)

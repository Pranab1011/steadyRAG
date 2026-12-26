"""Retrieval metrics for one question, and their mean over many.

Every function takes `ranked`, the passage IDs a search returned (best first), and
`relevant`, the set of IDs labelled relevant for that question. Labels are binary.

Decisions shared by all functions:
- Fewer than k results: the missing slots count as not relevant. A search that
  returns 3 results is scored on those 3; it is not excused for the other k - 3.
- A repeated ID in `ranked` raises ValueError. A real search never returns the same
  passage twice, so a repeat is a bug upstream (for example in rank fusion), and
  counting it would inflate recall and nDCG.
- An empty `relevant` set raises ValueError. No score is meaningful for such a
  question; the caller decides whether to drop it, and says so in the report.
- Unlabelled passages count as not relevant, as in the labels themselves.
"""

from collections import Counter
from math import log2


def _check(ranked: list[str], relevant: set[str], k: int) -> None:
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    if not relevant:
        raise ValueError("relevant is empty: no metric is defined for this question")
    if len(set(ranked)) != len(ranked):
        repeats = [doc_id for doc_id, n in Counter(ranked).items() if n > 1]
        raise ValueError(f"ranked contains repeated IDs: {repeats[:5]}")


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    """Share of the relevant passages found in the top k."""
    _check(ranked, relevant, k)
    found = sum(1 for doc_id in ranked[:k] if doc_id in relevant)
    return found / len(relevant)


def hit_rate_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    """1.0 if at least one relevant passage is in the top k, else 0.0."""
    _check(ranked, relevant, k)
    return 1.0 if any(doc_id in relevant for doc_id in ranked[:k]) else 0.0


def mrr_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    """1 / rank of the first relevant passage in the top k; 0.0 if there is none."""
    _check(ranked, relevant, k)
    for rank, doc_id in enumerate(ranked[:k], start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def _discount(rank: int) -> float:
    """What a relevant passage at this rank (1-based) is worth."""
    return 1.0 / log2(rank + 1)


def ndcg_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    """DCG of the top k divided by the best DCG possible in k slots."""
    _check(ranked, relevant, k)
    dcg = sum(
        _discount(rank)
        for rank, doc_id in enumerate(ranked[:k], start=1)
        if doc_id in relevant
    )
    ideal = sum(_discount(rank) for rank in range(1, min(k, len(relevant)) + 1))
    return dcg / ideal


def mean_over_questions(
    metric,
    run: dict[str, list[str]],
    relevant: dict[str, set[str]],
    k: int,
) -> float:
    """Average a metric over every question in `relevant`.

    A question the run has no results for scores 0, as if the search returned
    nothing. It is never skipped: skipping failed questions would hide failures
    and make a flaky system look better.
    """
    if not relevant:
        raise ValueError("no questions to average over")
    total = sum(metric(run.get(q, []), rel, k) for q, rel in relevant.items())
    return total / len(relevant)

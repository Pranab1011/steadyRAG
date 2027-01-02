"""Retrieval evaluation with ranx.

A run is {question_id: [passage IDs, best first]}; labels are {question_id: {passage_id: label}}.

Decisions ranx does not make for us:
- Ranked lists become scores n, n-1, ..., 1, so ranx keeps our order exactly.
  Given equal scores, ranx would break the tie by insertion order.
- A repeated passage ID raises ValueError. As a dict key it would silently collapse,
  and a real search never returns the same passage twice.
- A question with no results scores 0 rather than being skipped, so failures
  (timeouts, crashes) count against the system. ranx raises on missing questions
  unless asked to fill them in with empty results.
- A run with no results at all scores 0. ranx cannot build one and raises.
- Passages nobody judged count as not relevant.
"""

from ranx import Qrels, Run, evaluate

DEFAULT_METRICS = ["recall@5", "recall@50", "hit_rate@5", "mrr@10", "ndcg@10"]


def to_ranx_run(ranked_lists: dict[str, list[str]], name: str = "run") -> Run:
    scored = {}
    for question_id, ranked in ranked_lists.items():
        if len(set(ranked)) != len(ranked):
            raise ValueError(f"run for {question_id!r} contains repeated passage IDs")
        n = len(ranked)
        scored[question_id] = {doc_id: float(n - i) for i, doc_id in enumerate(ranked)}
    return Run(scored, name=name)


def evaluate_run(
    ranked_lists: dict[str, list[str]],
    qrels: dict[str, dict[str, int]],
    metrics: list[str] = DEFAULT_METRICS,
) -> dict[str, float]:
    """Mean of each metric over every question in `qrels`."""
    if not any(ranked_lists.values()):
        return {m: 0.0 for m in metrics}
    scores = evaluate(Qrels(qrels), to_ranx_run(ranked_lists), metrics, make_comparable=True)
    if len(metrics) == 1:  # ranx returns a bare float for a single metric
        return {metrics[0]: float(scores)}
    return {m: float(scores[m]) for m in metrics}

"""Hybrid search: merge ranked lists with Reciprocal Rank Fusion (RRF), via ranx.

RRF scores each passage sum(1 / (k + rank)) over the lists it appears in. It uses only
ranks, so BM25 scores and cosine similarities never have to be put on one scale.

Decisions:
- k = 60, the value from the original RRF paper and ranx's default.
- Each list is cut to `depth` before fusing, so every method contributes equally.
- Passages with equal fused scores are ordered by passage ID, so results are repeatable.
"""

from ranx import fuse

from steadyrag.eval.retrieval import to_ranx_run


def rrf(runs: list[dict[str, list[str]]], k: int = 60, depth: int = 100) -> dict[str, list[str]]:
    """Fuse runs ({question_id: ranked passage IDs}) into one run."""
    question_ids = sorted(set().union(*runs))
    # A run with no results at all adds nothing to the sum, and ranx cannot build it.
    runs = [run for run in runs if any(run.get(q) for q in question_ids)]
    if not runs:
        return {q: [] for q in question_ids}
    if len(runs) == 1:  # fusing one list keeps its order; ranx refuses to
        return {q: runs[0].get(q, [])[:depth] for q in question_ids}
    # ranx needs every run to hold every question; an empty list adds nothing to the sum.
    ranx_runs = [
        to_ranx_run({q: run.get(q, [])[:depth] for q in question_ids}, name=f"run{i}")
        for i, run in enumerate(runs)
    ]
    fused = fuse(runs=ranx_runs, method="rrf", params={"k": k}).to_dict()
    return {
        q: [doc for doc, _ in sorted(fused.get(q, {}).items(), key=lambda item: (-item[1], item[0]))]
        for q in question_ids
    }

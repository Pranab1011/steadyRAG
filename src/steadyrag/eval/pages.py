"""Score search by page: did it find the page that holds the answer?

Chunks change size from stage to stage, so chunk-level scores can't be compared.
Pages don't change. Ranked chunks are turned into a ranked list of pages, each page
placed where its best chunk was, and then scored with ranx.

Cut-offs count different pages, not chunks: hit_rate@5 asks whether an evidence page is
among the first 5 different pages. So search must return enough chunks to cover them.
"""

from collections.abc import Iterable, Mapping, Sequence

from ranx import Qrels, evaluate

from steadyrag.eval.retrieval import to_ranx_run

PAGE_METRICS = ["hit_rate@5", "recall@5", "mrr@10"]


def rank_pages(ranked_chunks: Iterable[str], pages_of: Mapping[str, Sequence[str]]) -> list[str]:
    """Pages in the order their first chunk appears. A chunk may cover several pages."""
    return list(dict.fromkeys(page for chunk in ranked_chunks for page in pages_of[chunk]))


def question_scores(
    ranked_pages: dict[str, list[str]], questions: list[dict], metrics: list[str] = PAGE_METRICS
) -> dict[str, dict[str, float]]:
    """{question ID: {metric: score}}, from one ranx call; each call costs about 2 seconds."""
    run = {q["id"]: ranked_pages.get(q["id"], []) for q in questions}
    if not any(run.values()):
        return {q: dict.fromkeys(metrics, 0.0) for q in run}
    scored = to_ranx_run(run)
    evaluate(Qrels({q["id"]: {page: 1 for page in q["pages"]} for q in questions}), scored, metrics, make_comparable=True)
    return {q: {m: float(scored.scores[m].get(q, 0.0)) for m in metrics} for q in run}


def average_by_type(scores: dict[str, dict[str, float]], questions: list[dict]) -> dict[str, dict[str, float]]:
    """{'all': means, 'chart': means, ...}, each with its question count `n`."""
    groups: dict[str, list[dict]] = {"all": [scores[q["id"]] for q in questions]}
    for q in questions:
        groups.setdefault(q["type"], []).append(scores[q["id"]])
    return {
        name: {"n": len(rows), **{m: sum(r[m] for r in rows) / len(rows) for m in rows[0]}}
        for name, rows in groups.items()
    }


def evaluate_by_type(
    ranked_pages: dict[str, list[str]], questions: list[dict], metrics: list[str] = PAGE_METRICS
) -> dict[str, dict[str, float]]:
    return average_by_type(question_scores(ranked_pages, questions, metrics), questions)

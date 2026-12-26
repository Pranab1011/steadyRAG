"""Stage 6: why bge-m3 misses, on the tuning questions only.

A miss is a question with no relevant passage in bge-m3's top K (5). Every passage in
the top K of every tuning question is tagged by its label and its article:
- relevant;
- judged not relevant, from an answer article (one holding a relevant passage for this
  question) or from another article;
- unjudged, from an answer article or another article. MIRACL's judges read only about
  10 passages per question, so an unjudged passage is not known to be wrong.

Each miss gets one signal, the first that applies:
1. "unjudged, answer article": a candidate for "unlabelled but probably right";
2. "judged not relevant, answer article": right article, wrong passage;
3. "other articles only": wrong topic, or something else to read.
Each miss also records the rank of its first relevant passage in the top DEPTH (100),
which says whether a reranker over the top 50 could reach it, and the same rank in BM25.

Decisions:
- Only the tuning questions are analysed. What we learn here changes later stages, so
  the held-out questions stay unseen and their scores stay honest.
- bge-m3 with exact search, the stage 4 reference. The HNSW setting chosen in stage 5
  agrees with it on over 99% of the top 10.
- Signals are not verdicts. stage6_misses.md lays out each miss for a person to read
  and give it a kind.

Outputs, in data/<dataset>/results/<subset>/: stage6_errors.json (counts and every
miss) and stage6_misses.md (for reading). Reused while the inputs are unchanged.

Usage: python -m steadyrag.eval.errors miracl-en --subset subset-100k-sib10-seed0
"""

import argparse
import hashlib
from collections import Counter

from steadyrag import results
from steadyrag.datasets import dataset_dir, load_manifest
from steadyrag.datasets.qrels import load_qrels
from steadyrag.datasets.subset import split_docid
from steadyrag.datasets.topics import load_topics
from steadyrag.embed import read_passages
from steadyrag.eval.split import split_questions
from steadyrag.search import bm25
from steadyrag.search.compare import load_vectors
from steadyrag.search.exact import exact_search

K = 5
DEPTH = 100
N_TUNE = 400
MODEL = "bge-m3"
RERANK_DEPTH = 50
TAGS = [
    "relevant",
    "judged not relevant, answer article",
    "judged not relevant, other article",
    "unjudged, answer article",
    "unjudged, other article",
]
SIGNALS = ["unjudged, answer article", "judged not relevant, answer article", "other articles only"]


def tag(docid: str, judged: dict[str, int], answer_articles: set[str]) -> str:
    if judged.get(docid, 0) > 0:
        return "relevant"
    label = "judged not relevant" if docid in judged else "unjudged"
    article = "answer article" if split_docid(docid)[0] in answer_articles else "other article"
    return f"{label}, {article}"


def first_relevant_rank(ranked: list[str], relevant: set[str]) -> int | None:
    return next((rank for rank, d in enumerate(ranked, 1) if d in relevant), None)


def rank_buckets() -> list[tuple[int, int]]:
    """Ranks a miss's first relevant passage can sit at: just below the top K, within
    reach of a reranker over the top RERANK_DEPTH, or deeper."""
    return [(K + 1, 10), (11, 20), (21, RERANK_DEPTH), (RERANK_DEPTH + 1, DEPTH)]


def rank_bucket(rank: int | None) -> str:
    if rank is None:
        return f"not in top {DEPTH}"
    if rank <= K:
        return f"1-{K}"
    return next(f"{lo}-{hi}" for lo, hi in rank_buckets() if lo <= rank <= hi)


def signal(top_tags: list[str]) -> str:
    return next((s for s in SIGNALS[:2] if s in top_tags), SIGNALS[2])


def analyse(vector_run: dict, bm25_run: dict, qrels: dict, question_ids: list[str]) -> dict:
    tag_counts, misses = Counter(), []
    bm25_only = vector_only = partial = 0
    for q in question_ids:
        judged = qrels[q]
        relevant = {d for d, label in judged.items() if label > 0}
        answer_articles = {split_docid(d)[0] for d in relevant}
        top = vector_run[q][:K]
        tags = [tag(d, judged, answer_articles) for d in top]
        tag_counts.update(tags)
        found = tags.count("relevant")
        bm25_rank = first_relevant_rank(bm25_run.get(q, []), relevant)
        bm25_hit = bm25_rank is not None and bm25_rank <= K
        if found:
            vector_only += not bm25_hit
            partial += found < min(K, len(relevant))
            continue
        bm25_only += bm25_hit
        misses.append({
            "question_id": q,
            "relevant": sorted(relevant),
            "top": [{"docid": d, "tag": t} for d, t in zip(top, tags)],
            "signal": signal(tags),
            "first_relevant_rank": first_relevant_rank(vector_run[q], relevant),
            "bm25_first_relevant_rank": bm25_rank,
        })
    shown = sum(tag_counts.values())
    return {
        "questions": len(question_ids),
        "misses": len(misses),
        "hits_missing_some_relevant": partial,
        "top_tag_share": {t: round(tag_counts[t] / shown, 4) if shown else 0.0 for t in TAGS},
        "misses_by_signal": {s: sum(m["signal"] == s for m in misses) for s in SIGNALS},
        "misses_by_first_relevant_rank": {
            b: sum(rank_bucket(m["first_relevant_rank"]) == b for m in misses)
            for b in [f"{lo}-{hi}" for lo, hi in rank_buckets()] + [f"not in top {DEPTH}"]
        },
        f"misses_within_rerank_depth_{RERANK_DEPTH}": sum(
            m["first_relevant_rank"] is not None and m["first_relevant_rank"] <= RERANK_DEPTH for m in misses
        ),
        "bm25_hits_where_vector_misses": bm25_only,
        "vector_hits_where_bm25_misses": vector_only,
        "miss_details": misses,
    }


def misses_markdown(misses: list[dict], topics: dict[str, str], passages: dict[str, dict], chars: int = 300) -> str:
    def line(docid):
        p = passages.get(docid)
        if p is None:
            return f"`{docid}` (not in the subset)"
        text = p["text"] if len(p["text"]) <= chars else p["text"][:chars].rsplit(" ", 1)[0] + " …"
        return f"`{docid}` **{p['title']}**: {text}"

    out = [
        f"# Stage 6: bge-m3 misses on the tuning questions ({len(misses)})",
        "",
        f"No relevant passage in the top {K}. Read each one and give it a kind: unlabelled but "
        "probably right / right article, wrong passage / wrong topic / exact words matter / "
        "bad or unclear question or labels.",
    ]
    for n, m in enumerate(misses, 1):
        rank, bm25_rank = m["first_relevant_rank"], m["bm25_first_relevant_rank"]
        out += [
            "",
            f"## {n}. {m['question_id']}: {topics[m['question_id']]}",
            "",
            f"Signal: {m['signal']}. First relevant passage: bge-m3 rank {rank or f'> {DEPTH}'}, "
            f"BM25 rank {bm25_rank or f'> {DEPTH}'}.",
            "",
            f"**Relevant ({len(m['relevant'])}):**",
            *[f"- {line(d)}" for d in m["relevant"]],
            "",
            f"**bge-m3 top {K}:**",
            *[f"{i}. [{t['tag']}] {line(t['docid'])}" for i, t in enumerate(m["top"], 1)],
            "",
            "**Kind:** ",
        ]
    return "\n".join(out) + "\n"


def run_analysis(dataset: str, subset: str, force: bool = False) -> dict:
    manifest = load_manifest(dataset)
    base = dataset_dir(dataset)
    passages_path = base / "processed" / subset / "passages.jsonl"
    passages_sha256 = hashlib.sha256(passages_path.read_bytes()).hexdigest()
    out_dir = base / "results" / subset
    out, review = out_dir / "stage6_errors.json", out_dir / "stage6_misses.md"
    inputs = {
        "passages_sha256": passages_sha256, "model": MODEL, "search": "exact", "k": K, "depth": DEPTH,
        "n_tune": N_TUNE, "bm25_settings": bm25.SETTINGS,
    }
    if not force and review.exists() and (saved := results.load_if_fresh(out, inputs)):
        return {**saved, "skipped": True, "path": str(out), "review": str(review)}

    qrels = load_qrels(base / manifest["files"]["qrels-dev"]["path"])
    topics = load_topics(base / manifest["files"]["topics-dev"]["path"])
    tune, _ = split_questions(list(topics), N_TUNE)

    passages_vectors, queries, pids, qids = load_vectors(base / "embeddings" / subset / MODEL)
    row = {q: i for i, q in enumerate(qids)}
    vector_run = exact_search(queries[[row[q] for q in tune]], passages_vectors, tune, pids, DEPTH)

    passages = read_passages(passages_path)
    index_dir = base / "indexes" / subset / "bm25"
    if bm25.is_current(index_dir, passages_sha256):
        index = bm25.BM25Index.load(index_dir)
    else:
        index = bm25.BM25Index.build(passages)
        index.save(index_dir, {"passages_sha256": passages_sha256})
    bm25_run = dict(zip(tune, index.search([topics[q] for q in tune], DEPTH)))

    analysis = analyse(vector_run, bm25_run, qrels, tune)
    by_id = {p["docid"]: p for p in passages}
    review.parent.mkdir(parents=True, exist_ok=True)
    review.write_text(misses_markdown(analysis["miss_details"], topics, by_id))
    result = results.save(out, inputs, {"dataset": dataset, "subset": subset, **analysis})
    return {**result, "skipped": False, "path": str(out), "review": str(review)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset")
    parser.add_argument("--subset", required=True)
    parser.add_argument("--force", action="store_true", help="rerun even if a saved result matches")
    args = parser.parse_args()
    result = run_analysis(args.dataset, args.subset, args.force)
    if result["skipped"]:
        print("saved result matches this subset and these settings; not rerun (use --force)")
    print(f"tuning questions: {result['questions']}, misses (no relevant passage in the top {K}): {result['misses']}")
    print(f"hits that still miss some relevant passages: {result['hits_missing_some_relevant']}")
    for key in ["top_tag_share", "misses_by_signal", "misses_by_first_relevant_rank"]:
        print(f"{key}: {result[key]}")
    print(f"misses within rerank depth {RERANK_DEPTH}: {result[f'misses_within_rerank_depth_{RERANK_DEPTH}']}")
    print(f"BM25 hits where bge-m3 misses: {result['bm25_hits_where_vector_misses']}; "
          f"bge-m3 hits where BM25 misses: {result['vector_hits_where_bm25_misses']}")
    print(f"wrote {result['path']} and {result['review']}")


if __name__ == "__main__":
    main()

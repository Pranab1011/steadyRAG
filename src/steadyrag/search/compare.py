"""Stage 4: compare BM25, vector and hybrid search on one subset, with one table.

Methods: BM25; exact vector search with bge-m3 and with e5-large; RRF of BM25 + bge-m3.
Each is scored on the tuning and the held-out questions separately. Nothing is tuned
here, so the two halves differ only by chance; later stages tune on one and report the
other.

Latency is measured per question, one at a time, on whatever machine runs this:
- vector search time excludes embedding the question (vectors are precomputed);
- hybrid time is BM25 + vector + fusion run one after another. A service would run
  BM25 and vector search in parallel, so its latency would be closer to the slower one.

The BM25 index is saved and reused while the subset and settings are unchanged.
Results go to data/<dataset>/results/<subset>/stage4_search_methods.json; a saved result
made from the same subset and settings is returned as is, unless force is set.

Usage: python -m steadyrag.search.compare miracl-en --subset subset-100k-sib10-seed0
"""

import argparse
import hashlib
import json
import time

import numpy as np
from ranx import Qrels
from ranx import compare as ranx_compare

from steadyrag.datasets import dataset_dir, load_manifest
from steadyrag.datasets.qrels import load_qrels
from steadyrag.datasets.topics import load_topics
from steadyrag import results
from steadyrag.embed import read_passages
from steadyrag.eval.retrieval import evaluate_run, to_ranx_run
from steadyrag.eval.split import split_questions
from steadyrag.search import bm25
from steadyrag.search.exact import exact_search
from steadyrag.search.hybrid import rrf

METRICS = ["recall@5", "recall@50", "hit_rate@5", "mrr@10", "ndcg@10"]
BASELINE = "bge-m3"
N_TUNE = 400
DEPTH = 100


def per_query(search_one, query_ids: list[str]) -> tuple[dict[str, list[str]], dict[str, float]]:
    """Run search_one(query_id) for each question; return the run and milliseconds per question.

    One untimed call first, so one-off start-up costs (JIT compilation, caches) are not
    counted against the first question.
    """
    search_one(query_ids[0])
    run, ms = {}, {}
    for q in query_ids:
        started = time.perf_counter()
        run[q] = search_one(q)
        ms[q] = (time.perf_counter() - started) * 1000
    return run, ms


def latency(ms: dict[str, float]) -> dict[str, float]:
    values = np.array(list(ms.values()))
    return {"p50_ms": round(float(np.percentile(values, 50)), 2), "p95_ms": round(float(np.percentile(values, 95)), 2)}


def significance(runs, qrels, question_ids, metric="ndcg@10", baseline=BASELINE) -> dict:
    """Paired Fisher randomization test of each method against the baseline, per question.

    Returns {method: {"p": p-value, "wins", "ties", "losses"}}, counted from the
    other method's side: wins are questions where it beats the baseline.
    """
    names = [baseline] + [m for m in runs if m != baseline]
    report = ranx_compare(
        Qrels({q: qrels[q] for q in question_ids}),
        [to_ranx_run({q: runs[m][q] for q in question_ids}, name=m) for m in names],
        [metric],
        stat_test="fisher",
        n_permutations=10_000,
        make_comparable=True,
    ).to_dict()
    out = {}
    for m in names[1:]:
        wtl = report[m]["win_tie_loss"][baseline][metric]
        out[m] = {"p": round(report[m]["comparisons"][baseline][metric], 4), "wins": wtl["W"], "ties": wtl["T"], "losses": wtl["L"]}
    return out


def load_vectors(directory):
    return (
        np.load(directory / "passages.npy"),
        np.load(directory / "queries.npy"),
        (directory / "passage_ids.txt").read_text().split(),
        (directory / "query_ids.txt").read_text().split(),
    )


def compare(dataset: str, subset: str, force: bool = False) -> dict:
    manifest = load_manifest(dataset)
    base = dataset_dir(dataset)
    passages_path = base / "processed" / subset / "passages.jsonl"
    passages_sha256 = hashlib.sha256(passages_path.read_bytes()).hexdigest()
    out = base / "results" / subset / "stage4_search_methods.json"
    inputs = {
        "passages_sha256": passages_sha256, "n_tune": N_TUNE, "depth": DEPTH, "rrf_k": 60,
        "bm25_settings": bm25.SETTINGS, "metrics": METRICS, "baseline": BASELINE,
        "significance": {"test": "fisher", "permutations": 10_000},
    }
    if not force and (saved := results.load_if_fresh(out, inputs)):
        return {**saved, "skipped": True, "path": str(out)}
    qrels = load_qrels(base / manifest["files"]["qrels-dev"]["path"])
    topics = load_topics(base / manifest["files"]["topics-dev"]["path"])
    query_ids = list(topics)
    tune, heldout = split_questions(query_ids, N_TUNE)

    runs, latencies, notes = {}, {}, {}

    index_dir = base / "indexes" / subset / "bm25"
    if bm25.is_current(index_dir, passages_sha256):
        index = bm25.BM25Index.load(index_dir)
        notes["bm25_index"] = "loaded"
    else:
        started = time.perf_counter()
        index = bm25.BM25Index.build(read_passages(passages_path))
        notes["bm25_index"] = f"built in {time.perf_counter() - started:.1f}s"
        index.save(index_dir, {"passages_sha256": passages_sha256})
    runs["bm25"], latencies["bm25"] = per_query(lambda q: index.search([topics[q]], DEPTH)[0], query_ids)
    notes["bm25_questions_with_no_match"] = sum(not docs for docs in runs["bm25"].values())

    for model in ["bge-m3", "e5-large"]:
        passages, queries, pids, qids = load_vectors(base / "embeddings" / subset / model)
        if qids != query_ids:
            raise ValueError(f"{model} question vectors are not in topics order")
        row = {q: i for i, q in enumerate(qids)}
        runs[model], latencies[model] = per_query(
            lambda q: exact_search(queries[row[q] : row[q] + 1], passages, [q], pids, DEPTH)[q], query_ids
        )

    def fuse_one(q):
        return rrf([{q: runs["bm25"][q]}, {q: runs["bge-m3"][q]}], depth=DEPTH)[q]

    hybrid = "hybrid rrf (bm25 + bge-m3)"
    runs[hybrid], fuse_ms = per_query(fuse_one, query_ids)
    latencies[hybrid] = {q: latencies["bm25"][q] + latencies["bge-m3"][q] + fuse_ms[q] for q in query_ids}

    rows = []
    for method, run in runs.items():
        row = {"method": method}
        for split_name, ids in [("tune", tune), ("heldout", heldout)]:
            scores = evaluate_run({q: run[q] for q in ids}, {q: qrels[q] for q in ids}, METRICS)
            row.update({f"{split_name} {m}": round(v, 4) for m, v in scores.items()})
        row.update(latency(latencies[method]))
        rows.append(row)

    result = results.save(out, inputs, {
        "dataset": dataset,
        "subset": subset,
        "questions": {"tune": len(tune), "heldout": len(heldout)},
        "notes": notes,
        "rows": rows,
        "significance_heldout_ndcg@10_vs_" + BASELINE: significance(runs, qrels, heldout),
    })
    return {**result, "skipped": False, "path": str(out)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset")
    parser.add_argument("--subset", required=True)
    parser.add_argument("--force", action="store_true", help="rerun even if a saved result matches")
    args = parser.parse_args()
    result = compare(args.dataset, args.subset, args.force)
    if result["skipped"]:
        print("saved result matches this subset and these settings; not rerun (use --force)")
    cols = ["heldout recall@5", "heldout recall@50", "heldout ndcg@10", "heldout mrr@10", "p50_ms", "p95_ms"]
    print(f"{'method':30}" + "".join(f"{c:>20}" for c in cols))
    for row in result["rows"]:
        print(f"{row['method']:30}" + "".join(f"{row[c]:>20}" for c in cols))
    print(json.dumps(result["notes"]))
    key = "significance_heldout_ndcg@10_vs_" + BASELINE
    print(f"{key} (p < 0.05 means the gap is unlikely to be chance):")
    for method, stats in result[key].items():
        print(f"  {method:30} {stats}")
    print(f"wrote {result['path']}")


if __name__ == "__main__":
    main()

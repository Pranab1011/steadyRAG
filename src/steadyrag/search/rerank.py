"""Stage 7: rerank the top 50 of bge-m3 and of the plain hybrid with a cross-encoder.

An embedding model encodes the question and each passage separately; a cross-encoder
reads them together and scores how well they fit, which is more precise and far slower.
So it only reorders the first search's top DEPTH (50).

Four rows, scored on the tuning and held-out questions like stage 4:
- bge-m3 (exact search) and hybrid RRF (BM25 + bge-m3), both cut to the top 50;
- each of them reranked by bge-reranker-v2-m3.
Cutting to 50 first means reranking changes only the order, never which passages are in
the list, so any change in recall@50 would be a bug.

Decisions:
- bge-reranker-v2-m3: built on the same backbone as bge-m3 (XLM-RoBERTa large, ~568M
  parameters), multilingual, reads up to 512 tokens of question + passage together.
  Its model card reports MIRACL results, and like the embedding models it may have been
  trained on MIRACL's training questions, which would flatter it here.
- Passage text is "title\\ntext", as for the embeddings; no prefixes.
- float16 on a GPU, like the embedding runs.
- One question at a time, its 50 pairs in one batch, so the time is what a service would
  see per request. One untimed question first, so loading and warm-up are not counted.
  Rerank time excludes the first search; stage 4 measured that (bge-m3 ~15 ms exact on
  CPU, ~2 ms with the stage 5 HNSW setting).
- Exact search for bge-m3, the stage 4 and stage 6 reference; the HNSW setting chosen in
  stage 5 agrees with it on over 99% of the top 10.

Outputs, in data/<dataset>/results/<subset>/:
- stage7_rerank.json: the table, rerank latency, significance against bge-m3;
- stage7_reranked_runs.json: the reranked top 50 per question, for stage 8.
Reused while the inputs are unchanged.

Usage: python -m steadyrag.search.rerank miracl-en --subset subset-100k-sib10-seed0
"""

import argparse
import hashlib
from dataclasses import asdict, dataclass

from steadyrag import results
from steadyrag.datasets import dataset_dir, load_manifest
from steadyrag.datasets.qrels import load_qrels
from steadyrag.datasets.topics import load_topics
from steadyrag.embed import read_passages
from steadyrag.eval.retrieval import evaluate_run
from steadyrag.eval.split import split_questions
from steadyrag.search import bm25
from steadyrag.search.compare import BASELINE, METRICS, N_TUNE, latency, load_vectors, per_query, significance
from steadyrag.search.exact import exact_search
from steadyrag.search.hybrid import rrf

DEPTH = 50
FIRST_STAGE_DEPTH = 100  # BM25 and bge-m3 lists fused for the hybrid, as in stage 4
HYBRID = "hybrid rrf (bm25 + bge-m3)"


@dataclass(frozen=True)
class RerankerModel:
    key: str
    hf_id: str
    revision: str
    max_tokens: int = 512


RERANKER = RerankerModel(
    key="bge-reranker-v2-m3",
    hf_id="BAAI/bge-reranker-v2-m3",
    revision="953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
)


def passage_text(passage: dict) -> str:
    return f"{passage['title']}\n{passage['text']}"


def load_reranker(model: RerankerModel, device: str):
    from sentence_transformers import CrossEncoder

    reranker = CrossEncoder(model.hf_id, revision=model.revision, max_length=model.max_tokens, device=device)
    if device == "cuda":
        reranker.model.half()
    return reranker


def rerank_one(reranker, question: str, candidates: list[str], texts: dict[str, str]) -> list[str]:
    """Order candidates by the reranker's score, best first; ties keep the first-stage order."""
    scores = reranker.predict([(question, texts[d]) for d in candidates], batch_size=len(candidates))
    order = sorted(range(len(candidates)), key=lambda i: (-float(scores[i]), i))
    return [candidates[i] for i in order]


def score_rows(runs: dict, qrels: dict, tune: list[str], heldout: list[str]) -> list[dict]:
    rows = []
    for method, run in runs.items():
        row = {"method": method}
        for split_name, ids in [("tune", tune), ("heldout", heldout)]:
            scores = evaluate_run({q: run[q] for q in ids}, {q: qrels[q] for q in ids}, METRICS)
            row.update({f"{split_name} {m}": round(v, 4) for m, v in scores.items()})
        row["tune misses@5"] = round((1 - row["tune hit_rate@5"]) * len(tune))
        rows.append(row)
    return rows


def run_rerank(dataset: str, subset: str, device: str, force: bool = False) -> dict:
    manifest = load_manifest(dataset)
    base = dataset_dir(dataset)
    passages_path = base / "processed" / subset / "passages.jsonl"
    passages_sha256 = hashlib.sha256(passages_path.read_bytes()).hexdigest()
    out_dir = base / "results" / subset
    out, runs_out = out_dir / "stage7_rerank.json", out_dir / "stage7_reranked_runs.json"
    inputs = {
        "passages_sha256": passages_sha256, "reranker": asdict(RERANKER), "depth": DEPTH,
        "first_stage_depth": FIRST_STAGE_DEPTH, "rrf_k": 60, "bm25_settings": bm25.SETTINGS,
        "n_tune": N_TUNE, "metrics": METRICS, "dtype": "float16" if device == "cuda" else "float32",
    }
    if not force and runs_out.exists() and (saved := results.load_if_fresh(out, inputs)):
        return {**saved, "skipped": True, "path": str(out), "runs_path": str(runs_out)}

    qrels = load_qrels(base / manifest["files"]["qrels-dev"]["path"])
    topics = load_topics(base / manifest["files"]["topics-dev"]["path"])
    query_ids = list(topics)
    tune, heldout = split_questions(query_ids, N_TUNE)

    passage_vectors, queries, pids, qids = load_vectors(base / "embeddings" / subset / BASELINE)
    if qids != query_ids:
        raise ValueError(f"{BASELINE} question vectors are not in topics order")
    vector_run = exact_search(queries, passage_vectors, qids, pids, FIRST_STAGE_DEPTH)

    passages = read_passages(passages_path)
    index_dir = base / "indexes" / subset / "bm25"
    if bm25.is_current(index_dir, passages_sha256):
        index = bm25.BM25Index.load(index_dir)
    else:
        index = bm25.BM25Index.build(passages)
        index.save(index_dir, {"passages_sha256": passages_sha256})
    bm25_run = dict(zip(query_ids, index.search([topics[q] for q in query_ids], FIRST_STAGE_DEPTH)))
    hybrid_run = rrf([bm25_run, vector_run], depth=FIRST_STAGE_DEPTH)

    first_stage = {
        BASELINE: {q: vector_run[q][:DEPTH] for q in query_ids},
        HYBRID: {q: hybrid_run[q][:DEPTH] for q in query_ids},
    }
    texts = {p["docid"]: passage_text(p) for p in passages}

    reranker = load_reranker(RERANKER, device)
    if device == "cuda":
        import torch

        torch.cuda.reset_peak_memory_stats()
    reranked, rerank_latency = {}, {}
    for method, run in first_stage.items():
        name = f"{method} + rerank"
        reranked[name], ms = per_query(lambda q: rerank_one(reranker, topics[q], run[q], texts), query_ids)
        rerank_latency[name] = latency(ms)

    runs = {**first_stage, **reranked}
    rows = score_rows(runs, qrels, tune, heldout)
    for row in rows:
        row.update(rerank_latency.get(row["method"], {"p50_ms": None, "p95_ms": None}))

    results.save(runs_out, inputs, {"runs": reranked})
    result = results.save(out, inputs, {
        "dataset": dataset,
        "subset": subset,
        "questions": {"tune": len(tune), "heldout": len(heldout)},
        "device": device,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device == "cuda" else None,
        "latency_note": f"rerank only: {DEPTH} pairs per question in one batch; first-stage search not included",
        "rows": rows,
        "significance_heldout_ndcg@10_vs_" + BASELINE: significance(runs, qrels, heldout),
    })
    return {**result, "skipped": False, "path": str(out), "runs_path": str(runs_out)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset")
    parser.add_argument("--subset", required=True)
    parser.add_argument("--device", default=None, help="cuda, mps or cpu (default: best available)")
    parser.add_argument("--force", action="store_true", help="rerun even if a saved result matches")
    args = parser.parse_args()

    import torch

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    result = run_rerank(args.dataset, args.subset, device, args.force)
    if result["skipped"]:
        print("saved result matches this subset and these settings; not rerun (use --force)")
    cols = ["heldout recall@5", "heldout recall@50", "heldout ndcg@10", "heldout mrr@10", "tune misses@5", "p50_ms", "p95_ms"]
    print(f"{'method':36}" + "".join(f"{c:>18}" for c in cols))
    for row in result["rows"]:
        print(f"{row['method']:36}" + "".join(f"{str(row[c]):>18}" for c in cols))
    print(result["latency_note"], "| device:", result["gpu"] or result["device"],
          "| peak GPU memory (GB):", result["peak_gpu_memory_gb"])
    key = "significance_heldout_ndcg@10_vs_" + BASELINE
    print(f"{key} (p < 0.05 means the gap is unlikely to be chance):")
    for method, stats in result[key].items():
        print(f"  {method:36} {stats}")
    print(f"wrote {result['path']} and {result['runs_path']}")


if __name__ == "__main__":
    main()

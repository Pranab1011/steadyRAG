"""Phase 1's search: the steadyRAG pipeline over a set of page chunks, scored by page.

BM25 and bge-m3 (exact search) each return their top 100 chunks, RRF fuses them, and
bge-reranker-v2-m3 reorders the fused top 50. Every stage of phase 1 runs this same
search on its own chunks, so a change in score comes from the chunks.

Decisions:
- BM25 runs on this machine; the GPU part (embedding, exact search, reranking) runs on
  Modal (deploy/modal_search.py) or any CUDA machine.
- Exact search, not an index: there are under 20,000 chunks, and nothing is approximated.
- Chunks are longer than steadyRAG's passages, so both models read up to MAX_TOKENS
  instead of 512: enough for the largest chunk tried (1,024) plus the question, which
  the reranker reads together. With less room it would cut the end of the chunk.
- Passage vectors are cached by a hash of the texts and the model settings.

Outputs in data/ohr-bench/results/<chunks>/: runs.json (ranked chunks per method) and
scores.json (page scores per method, split and question type).

Usage:
  modal run --detach deploy/modal_search.py --chunks stored-text-fixed512-64, then python deploy/modal_search.py stored-text-fixed512-64
  python -m steadyrag.search.pages stored-text-fixed512-64      # score saved runs again
"""

import argparse
import hashlib
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from steadyrag.datasets import dataset_dir
from steadyrag.embed import MODELS, encode, load_encoder
from steadyrag.eval.pages import average_by_type, question_scores, rank_pages
from steadyrag.search.exact import exact_search
from steadyrag.search.hybrid import rrf
from steadyrag.search.rerank import RERANKER, load_reranker

DATASET = "ohr-bench"
MAX_TOKENS = 1280
FIRST_STAGE_DEPTH = 100
RERANK_DEPTH = 50
EMBEDDER = replace(MODELS["bge-m3"], max_tokens=MAX_TOKENS)
CROSS_ENCODER = replace(RERANKER, max_tokens=MAX_TOKENS)


def bm25_search(chunks: list[dict], questions: list[dict]) -> dict[str, list[str]]:
    from steadyrag.search.bm25 import BM25Index

    index = BM25Index.build([{"docid": c["docid"], "title": "", "text": c["text"]} for c in chunks])
    return dict(zip([q["id"] for q in questions], index.search([q["question"] for q in questions], FIRST_STAGE_DEPTH)))


def vectors_file(texts: list[str], max_tokens: int = MAX_TOKENS) -> str:
    settings = asdict(replace(EMBEDDER, max_tokens=max_tokens))
    return hashlib.sha256(json.dumps([settings, texts]).encode()).hexdigest()[:20] + ".npy"


def embed_cached(encoder, texts: list[str], cache_dir: Path, batch_size: int) -> tuple[np.ndarray, bool]:
    path = cache_dir / vectors_file(texts)
    if path.exists():
        return np.load(path), True
    vectors = encode(encoder, texts, batch_size)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(path, vectors)
    return vectors, False


def gpu_search(
    chunks: list[dict], questions: list[dict], bm25_run: dict, cache_dir: Path, device: str = "cuda", batch_size: int = 64
) -> dict:
    """{"runs": {method: {question ID: ranked chunk IDs}}, "seconds": {step: time}}"""
    clock, seconds = time.perf_counter, {}
    started = clock()
    encoder = load_encoder(EMBEDDER, device)
    seconds["load_encoder"] = clock() - started

    started = clock()
    vectors, cached = embed_cached(encoder, [c["text"] for c in chunks], cache_dir, batch_size)
    seconds["embed_chunks (cached)" if cached else "embed_chunks"] = clock() - started
    query_vectors = encode(encoder, [q["question"] for q in questions], batch_size)
    del encoder

    question_ids, chunk_ids = [q["id"] for q in questions], [c["docid"] for c in chunks]
    vector_run = exact_search(query_vectors, vectors, question_ids, chunk_ids, FIRST_STAGE_DEPTH)
    hybrid_run = rrf([bm25_run, vector_run], depth=FIRST_STAGE_DEPTH)

    started = clock()
    reranker = load_reranker(CROSS_ENCODER, device)
    seconds["load_reranker"] = clock() - started
    text_of = {c["docid"]: c["text"] for c in chunks}
    pairs = [(q, d) for q in questions for d in hybrid_run[q["id"]][:RERANK_DEPTH]]
    started = clock()
    scores = reranker.predict([(q["question"], text_of[d]) for q, d in pairs], batch_size=batch_size)
    seconds["rerank"] = clock() - started
    scored: dict[str, list] = {q: [] for q in question_ids}
    for (q, d), score in zip(pairs, scores):
        scored[q["id"]].append((-float(score), len(scored[q["id"]]), d))  # ties keep the hybrid order
    reranked = {q: [d for _, _, d in sorted(rows)] for q, rows in scored.items()}

    return {
        "runs": {"bm25": bm25_run, "bge-m3": vector_run, "hybrid": hybrid_run, "hybrid + rerank": reranked},
        "seconds": {k: round(v, 1) for k, v in seconds.items()},
    }


def score(runs: dict, chunks: list[dict], questions: list[dict]) -> dict:
    """{method: {split: {"all" or question type: page scores}}}"""
    pages_of = {c["docid"]: c["pages"] for c in chunks}
    out = {}
    for method, run in runs.items():
        scores = question_scores({q: rank_pages(found, pages_of) for q, found in run.items()}, questions)
        out[method] = {
            split: average_by_type(scores, [q for q in questions if q["split"] == split])
            for split in ("tune", "heldout")
        }
    return out


def load_inputs(name: str) -> tuple[list[dict], list[dict], Path]:
    from steadyrag.datasets.ohrbench import load_jsonl

    root = dataset_dir(DATASET)
    return (
        load_jsonl(root / "chunks" / name / "chunks.jsonl"),
        load_jsonl(root / "goldset" / "gold.jsonl"),
        root / "results" / name,
    )


def print_scores(scores: dict):
    for split in ("tune", "heldout"):
        print(f"\n{split}: answer page in the first 5 pages (hit_rate@5), and mrr@10")
        kinds = list(next(iter(scores.values()))[split])
        counts = next(iter(scores.values()))[split]
        print(f"{'':18}" + "".join(f"{k + ' ' + str(counts[k]['n']):>20}" for k in kinds))
        for method, by_split in scores.items():
            cells = (by_split[split][k] for k in kinds)
            print(f"{method:18}" + "".join(f"{s['hit_rate@5']:>12.3f}{s['mrr@10']:>8.3f}" for s in cells))


def save_scores(name: str):
    chunks, questions, out = load_inputs(name)
    saved = json.loads((out / "runs.json").read_text())
    scores = score(saved["runs"], chunks, questions)
    (out / "scores.json").write_text(json.dumps(scores, indent=2) + "\n")
    print_scores(scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("chunks")
    save_scores(parser.parse_args().chunks)

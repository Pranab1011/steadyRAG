"""Stage 13: search the bge-m3 index while bge-m3 is down, with SteadyVec's translator.

The question side of an outage: the index was built with bge-m3 and stays as it is, but
bge-m3 cannot embed questions. SteadyVec's Embedder is given bge-m3 as the main model,
multilingual-e5-large as the backup and Queryn's e5 -> bge-m3 translator. The main model
is made to fail (it raises ConnectionError, which SteadyVec counts as an outage), so every
question is embedded by e5 and translated before it searches the bge-m3 index.

Rows, on the 399 held-out questions, with recall@5, recall@50 and nDCG@10:
- normal: bge-m3 questions (through the same Embedder before the outage);
- outage, translated: e5 -> translator -> bge-m3 index, plain question and with e5's
  "query: " prefix (the translator was trained on plain text, so the prefix may hurt);
- outage, untranslated: e5 vectors searched against the bge-m3 index as they are, both
  ways (what a fallback without translation would do; SteadyVec refuses to build that);
- BM25 only: what is left without any vector search;
- hybrid RRF with BM25, normal and translated (plain), as the service would search.
Also: the cosine between each question's translated vector and its real bge-m3 vector,
the translation time per question, and a paired significance test of each row against
BM25 (does translation beat keyword search?).

Decisions:
- Use SteadyVec as a library, pinned to commit STEADYVEC_COMMIT; the translator is
  QuerynAi/queryn-adapter-me5-large_to_bge-m3 at TRANSLATOR_REVISION, the revision
  SteadyVec's catalogue lists, checked before use. It runs here through SteadyVec's
  local_translator (onnxruntime on CPU).
- Question vectors are the ones stage 3 saved (bge-m3, e5 with and without "query: "),
  so this stage needs no GPU. The Embedder's model functions look them up by question.
- Exact search over the saved bge-m3 passage vectors, as in stages 4, 6 and 7, so the
  rows differ only in the question vectors, not in an index's approximation.

Output: data/<dataset>/results/<subset>/stage13_outage.json, reused while inputs are unchanged.

Needs: pip install "steadyvec[hosting] @ git+https://github.com/Pranab1011/steadyvec@<STEADYVEC_COMMIT>"
Usage: python -m steadyrag.outage miracl-en --subset subset-100k-sib10-seed0
"""

import argparse
import json
import time

import numpy as np

from steadyrag import results
from steadyrag.datasets import dataset_dir, load_manifest
from steadyrag.datasets.qrels import load_qrels
from steadyrag.datasets.topics import load_topics
from steadyrag.eval.retrieval import evaluate_run
from steadyrag.eval.split import split_questions
from steadyrag.search import bm25
from steadyrag.search.compare import N_TUNE, load_vectors, significance
from steadyrag.search.exact import exact_search
from steadyrag.search.hybrid import rrf

STEADYVEC_COMMIT = "afd767b660085e51b951dfebc0f24a42de1a9d9f"
TRANSLATOR_REPO = "QuerynAi/queryn-adapter-me5-large_to_bge-m3"
TRANSLATOR_REVISION = "753ba72729fe3cafc214091c9b0199d055c295af"
MAIN, BACKUP = "bge-m3", "multilingual-e5-large"
METRICS = ["recall@5", "recall@50", "ndcg@10"]
DEPTH = 100
BM25 = "bm25 only"
ROWS = {
    "normal": "normal (bge-m3)",
    "translated": "outage: e5 -> translator, plain question",
    "translated_prefix": "outage: e5 -> translator, 'query: ' prefix",
    "raw": "outage: e5 untranslated, plain question",
    "raw_prefix": "outage: e5 untranslated, 'query: ' prefix",
    "hybrid_normal": "hybrid rrf, normal (bm25 + bge-m3)",
    "hybrid_translated": "hybrid rrf, outage (bm25 + translated, plain)",
}


def load_translator():
    """SteadyVec's e5 -> bge-m3 translator, after checking it is the pinned revision."""
    from steadyvec.hosting import listed_translator, local_translator

    listed = listed_translator(BACKUP, MAIN)
    if (listed["repo"], listed["revision"]) != (TRANSLATOR_REPO, TRANSLATOR_REVISION):
        raise ValueError(f"SteadyVec lists {listed['repo']}@{listed['revision']}, not {TRANSLATOR_REPO}@{TRANSLATOR_REVISION}")
    return local_translator(BACKUP, MAIN)


def outage_embedder(main_vectors: dict[str, np.ndarray], backup_vectors: dict[str, np.ndarray], translator):
    """A SteadyVec Embedder over saved vectors, and a switch that takes the main model down."""
    from steadyvec import Embedder, embedding_model

    state = {"down": False}

    @embedding_model(MAIN)
    def main_model(texts):
        if state["down"]:
            raise ConnectionError("simulated bge-m3 outage")
        return np.stack([main_vectors[t] for t in texts])

    @embedding_model(BACKUP)
    def backup_model(texts):
        return np.stack([backup_vectors[t] for t in texts])

    # retry_after: stay on the backup for the whole run instead of trying bge-m3 again
    return Embedder(main_model, backup_model, translator, retry_after=24 * 3600), state


def embed_each(embed, texts: list[str]) -> tuple[np.ndarray, list[float], set]:
    """One question per call, as a service would, timed; also which (model, translated) answered."""
    vectors, ms, sources = [], [], set()
    for text in texts:
        started = time.perf_counter()
        out = embed([text])
        ms.append((time.perf_counter() - started) * 1000)
        vectors.append(out[0])
        sources.add((out.model, out.translated))
    return np.asarray(vectors, dtype=np.float32), ms, sources


def score(runs: dict, qrels: dict, ids: list[str]) -> list[dict]:
    rows = []
    for name, run in runs.items():
        scores = evaluate_run({q: run[q] for q in ids}, {q: qrels[q] for q in ids}, METRICS)
        rows.append({"method": name, **{f"heldout {m}": round(v, 4) for m, v in scores.items()}})
    return rows


def run_outage(dataset: str, subset: str, translator=None, force: bool = False) -> dict:
    base = dataset_dir(dataset)
    manifest = load_manifest(dataset)
    emb = base / "embeddings" / subset
    out = base / "results" / subset / "stage13_outage.json"
    passages_sha256 = json.loads((emb / "bge-m3" / "info.json").read_text())["passages_sha256"]
    inputs = {"passages_sha256": passages_sha256, "steadyvec": STEADYVEC_COMMIT, "translator": TRANSLATOR_REPO,
              "translator_revision": TRANSLATOR_REVISION, "metrics": METRICS, "depth": DEPTH, "n_tune": N_TUNE,
              "rows": ROWS, "bm25_settings": bm25.SETTINGS}
    if not force and (saved := results.load_if_fresh(out, inputs)):
        return {**saved, "skipped": True, "path": str(out)}

    qrels = load_qrels(base / manifest["files"]["qrels-dev"]["path"])
    topics = load_topics(base / manifest["files"]["topics-dev"]["path"])
    _, heldout = split_questions(list(topics), N_TUNE)
    passages, bge_queries, pids, qids = load_vectors(emb / "bge-m3")
    e5_dir = emb / "e5-large"
    if (e5_dir / "query_ids.txt").read_text().split() != qids:
        raise ValueError("bge-m3 and e5 question vectors are in different orders")
    row = {q: i for i, q in enumerate(qids)}
    texts = [topics[q] for q in heldout]
    by_text = {name: {topics[q]: vecs[row[q]] for q in heldout} for name, vecs in
               [("bge", bge_queries), ("e5", np.load(e5_dir / "queries.npy")),
                ("e5_plain", np.load(e5_dir / "queries_noprefix.npy"))]}

    translator = translator or load_translator()
    vectors, timing, sources = {}, {}, {}
    for name, e5 in [("translated", "e5_plain"), ("translated_prefix", "e5")]:
        embed, state = outage_embedder(by_text["bge"], by_text[e5], translator)
        vectors["normal"], _, sources["normal"] = embed_each(embed, texts)
        state["down"] = True
        vectors[name], timing[name], sources[name] = embed_each(embed, texts)
    vectors["raw"] = np.stack([by_text["e5_plain"][t] for t in texts])
    vectors["raw_prefix"] = np.stack([by_text["e5"][t] for t in texts])

    runs = {ROWS[k]: exact_search(v, passages, heldout, pids, DEPTH) for k, v in vectors.items()}
    index = bm25.BM25Index.load(base / "indexes" / subset / "bm25")
    runs[BM25] = dict(zip(heldout, index.search(texts, DEPTH)))
    runs[ROWS["hybrid_normal"]] = rrf([runs[BM25], runs[ROWS["normal"]]], depth=DEPTH)
    runs[ROWS["hybrid_translated"]] = rrf([runs[BM25], runs[ROWS["translated"]]], depth=DEPTH)

    order = [ROWS["normal"], ROWS["translated"], ROWS["translated_prefix"], ROWS["raw"], ROWS["raw_prefix"], BM25,
             ROWS["hybrid_normal"], ROWS["hybrid_translated"]]
    runs = {name: runs[name] for name in order}

    def cosine(name):
        return round(float(np.mean(np.sum(vectors[name] * vectors["normal"], axis=1))), 4)

    result = results.save(out, inputs, {
        "dataset": dataset, "subset": subset, "questions": len(heldout),
        "rows": score(runs, qrels, heldout),
        "cosine_with_real_bge_m3": {ROWS[k]: cosine(k) for k in ["translated", "translated_prefix", "raw", "raw_prefix"]},
        "outage_path_ms_per_question": {ROWS[k]: {"p50": round(float(np.percentile(v, 50)), 3),
                                                  "p95": round(float(np.percentile(v, 95)), 3)} for k, v in timing.items()},
        "answered_by": {ROWS[k]: sorted([list(s) for s in v]) for k, v in sources.items()},
        "significance_heldout_ndcg@10_vs_bm25": significance(runs, qrels, heldout, baseline=BM25),
    })
    return {**result, "skipped": False, "path": str(out)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset")
    parser.add_argument("--subset", required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    result = run_outage(args.dataset, args.subset, force=args.force)
    if result["skipped"]:
        print("saved result matches these vectors and settings; not rerun (use --force)")
    cols = [f"heldout {m}" for m in METRICS]
    print(f"{'method':50}" + "".join(f"{c:>20}" for c in cols))
    for row in result["rows"]:
        print(f"{row['method']:50}" + "".join(f"{row[c]:>20}" for c in cols))
    for key in ["cosine_with_real_bge_m3", "outage_path_ms_per_question", "answered_by", "significance_heldout_ndcg@10_vs_bm25"]:
        print(key, json.dumps(result[key], indent=2))
    print(f"wrote {result['path']}")


if __name__ == "__main__":
    main()

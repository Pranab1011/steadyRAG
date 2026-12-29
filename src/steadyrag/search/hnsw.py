"""Stage 5: Qdrant's HNSW index against exact search, over a grid of settings.

For each index setting (M, and optionally int8 quantisation or float16 storage) a collection is built
from the saved bge-m3 vectors, then every question is searched at several `ef`
values. Each search is compared with Qdrant's exact search, run once on the first
(float32) collection:
- overlap@10: the share of the exact top 10 that HNSW also returns. This is the usual
  "recall" of an approximate index, measured against exact search, not the labels;
- nDCG@10 against the labels, on the tuning and the held-out questions;
- latency per question, through the client, on this machine.

Decisions:
- Searches ask for the top 10. Qdrant searches with max(ef, limit) candidates, so an
  ef below 10 would behave like 10.
- ef_construct stays at Qdrant's default, 100; only M changes.
- The chosen ef is the smallest whose overlap@10 on the tuning questions reaches
  TARGET_OVERLAP. Its held-out numbers are the ones to report.
- With int8 quantisation the graph is searched with the small int8 vectors, then the
  candidates are re-scored with the full float32 vectors (rescore = True).
- With float16 storage Qdrant keeps every vector at half size and nothing re-scores
  them. Because exact search ran on float32, float16's rounding shows up in its
  overlap@10.
- Point IDs are row numbers (Qdrant accepts only integers or UUIDs); passage IDs are
  mapped back from the row order of passage_ids.txt.
- Indexing is waited for up to INDEX_TIMEOUT_S; the share of vectors actually indexed
  is recorded, because Qdrant leaves small segments unindexed and searches them exactly.

Usage:
  python -m steadyrag.search.hnsw miracl-en --subset subset-100k-sib10-seed0 --qdrant-dir /content/qdrant
--qdrant-dir downloads and starts a local Qdrant server there when the sweep has to run
(Linux only); without it, a server must already be running at --url.
A saved result made from the same vectors and settings is not rerun unless --force.
"""

import argparse
import json
import os
import subprocess
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models

from steadyrag import results
from steadyrag.datasets import dataset_dir, load_manifest
from steadyrag.datasets.qrels import load_qrels
from steadyrag.eval.retrieval import evaluate_run
from steadyrag.eval.split import split_questions

QDRANT_VERSION = "v1.21.0"
CONFIGS = [
    {"m": 8},
    {"m": 16},
    {"m": 32},
    {"m": 16, "quantization": "int8"},
    {"m": 16, "datatype": "float16"},
]
EF_VALUES = [10, 16, 32, 64, 128, 256]
EF_CONSTRUCT = 100
K = 10
TARGET_OVERLAP = 0.99
INDEX_TIMEOUT_S = 900
N_TUNE = 400
MODEL = "bge-m3"


def start_server(workdir: Path, version: str = QDRANT_VERSION, port: int = 6333) -> subprocess.Popen:
    """Download the static (musl) Linux Qdrant binary from its GitHub release (once) and run it in the background.

    The glibc build needs a newer glibc than Colab has (v1.21.0 wants 2.43; Colab has 2.39).
    Returns None if a server already answers on the port.
    """
    if _ready(port):
        return None
    bindir = workdir / f"{version}-musl"
    bindir.mkdir(parents=True, exist_ok=True)
    binary = bindir / "qdrant"
    if not binary.exists():
        url = f"https://github.com/qdrant/qdrant/releases/download/{version}/qdrant-x86_64-unknown-linux-musl.tar.gz"
        archive = bindir / "qdrant.tar.gz"
        urllib.request.urlretrieve(url, archive)
        with tarfile.open(archive) as tar:
            tar.extract("qdrant", bindir)
    binary.chmod(0o755)  # a copy restored from a Kaggle output loses the executable bit
    env = {**os.environ, "QDRANT__STORAGE__STORAGE_PATH": str(workdir / "storage"), "QDRANT__SERVICE__HTTP_PORT": str(port)}
    log = open(workdir / "qdrant.log", "w")
    process = subprocess.Popen([str(binary)], cwd=workdir, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    for _ in range(60):
        if _ready(port):
            return process
        time.sleep(1)
    process.kill()
    raise RuntimeError(f"Qdrant did not start; see {workdir / 'qdrant.log'}")


def _ready(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://localhost:{port}/readyz", timeout=1):
            return True
    except OSError:
        return False


def build_collection(client: QdrantClient, name: str, vectors: np.ndarray, config: dict, wait_for_index: bool = True) -> tuple[float, float]:
    """(Re)create a collection with this HNSW config, upload the vectors, wait for indexing.

    Returns (seconds, share of vectors indexed).
    """
    if client.collection_exists(name):
        client.delete_collection(name)
    quantization = None
    if config.get("quantization") == "int8":
        quantization = models.ScalarQuantization(
            scalar=models.ScalarQuantizationConfig(type=models.ScalarType.INT8, always_ram=True)
        )
    started = time.perf_counter()
    client.create_collection(
        name,
        vectors_config=models.VectorParams(
            size=vectors.shape[1],
            distance=models.Distance.DOT,
            datatype=models.Datatype.FLOAT16 if config.get("datatype") == "float16" else None,
        ),
        hnsw_config=models.HnswConfigDiff(m=config["m"], ef_construct=EF_CONSTRUCT),
        quantization_config=quantization,
    )
    for start in range(0, len(vectors), 1000):
        batch = vectors[start : start + 1000]
        client.upsert(name, models.Batch(ids=list(range(start, start + len(batch))), vectors=batch.tolist()), wait=True)
    indexed = 0
    while wait_for_index:
        info = client.get_collection(name)
        indexed = info.indexed_vectors_count or 0
        if info.status == models.CollectionStatus.GREEN and indexed >= len(vectors):
            break
        if time.perf_counter() - started > INDEX_TIMEOUT_S:
            break
        time.sleep(1)
    return time.perf_counter() - started, indexed / len(vectors)


def search(client: QdrantClient, name: str, vector: np.ndarray, k: int, ef: int | None = None, exact: bool = False, rescore: bool | None = None) -> list[int]:
    quantization = models.QuantizationSearchParams(rescore=rescore) if rescore is not None else None
    hits = client.query_points(
        name,
        query=vector.tolist(),
        limit=k,
        search_params=models.SearchParams(hnsw_ef=ef, exact=exact, quantization=quantization),
    ).points
    return [hit.id for hit in hits]


def overlap(approx: list, exact: list) -> float:
    return len(set(approx) & set(exact)) / len(exact) if exact else 1.0


def timed_searches(client, name, queries, **params) -> tuple[list[list[int]], list[float]]:
    search(client, name, queries[0], K, **params)  # warm-up, not timed
    results, ms = [], []
    for vector in queries:
        started = time.perf_counter()
        results.append(search(client, name, vector, K, **params))
        ms.append((time.perf_counter() - started) * 1000)
    return results, ms


def collection_disk_mb(storage: Path | None, name: str, settle_s: int = 300) -> tuple[float | None, float | None]:
    """(total MB, write-ahead-log MB) of a collection's folder, once it stops changing.

    After indexing, Qdrant still holds the unindexed copy until it swaps in the new
    segment and deletes the old one; measuring straight away can count the data twice.
    """
    if storage is None:
        return None, None
    folder = storage / "collections" / name

    def mb(files):
        return round(sum(f.stat().st_size for f in files if f.is_file()) / 1e6, 1)

    previous = None
    for _ in range(settle_s):
        files = list(folder.rglob("*"))
        building = any("temp_segments" in f.parts and f.is_file() for f in files)
        total = mb(files)
        if total == previous and not building:
            break
        previous = total
        time.sleep(1)
    return total, mb(f for f in files if "wal" in f.parts)


def sweep(
    client, passages, queries, passage_ids, query_ids, qrels,
    storage: Path | None = None, configs=CONFIGS, ef_values=EF_VALUES, wait_for_index=True,
) -> dict:
    tune, heldout = split_questions(query_ids, N_TUNE)

    def labelled_run(rows_per_query):
        return {q: [passage_ids[i] for i in rows] for q, rows in zip(query_ids, rows_per_query)}

    def ndcg(run, ids):
        return round(evaluate_run({q: run[q] for q in ids}, {q: qrels[q] for q in ids}, ["ndcg@10"])["ndcg@10"], 4)

    def pct(ms, q):
        return round(float(np.percentile(ms, q)), 2)

    rows, exact_results = [], None
    for config in configs:
        name = "bge_m3_" + "_".join(f"{k}{v}" for k, v in config.items())
        build_seconds, indexed_share = build_collection(client, name, passages, config, wait_for_index)
        rescore = True if config.get("quantization") else None
        if exact_results is None:
            exact_results, exact_ms = timed_searches(client, name, queries, exact=True)
            exact_run = labelled_run(exact_results)
            rows.append({"config": "exact", "ef": None, "overlap@10": 1.0,
                         "tune ndcg@10": ndcg(exact_run, tune), "heldout ndcg@10": ndcg(exact_run, heldout),
                         "p50_ms": pct(exact_ms, 50), "p95_ms": pct(exact_ms, 95), "build_s": None, "indexed_share": None, "disk_mb": None, "wal_mb": None})
        disk, wal = collection_disk_mb(storage, name)
        for ef in ef_values:
            found, ms = timed_searches(client, name, queries, ef=ef, rescore=rescore)
            per_q = {q: overlap(r, e) for q, r, e in zip(query_ids, found, exact_results)}
            run = labelled_run(found)
            rows.append({
                "config": name, "ef": ef,
                "overlap@10": round(float(np.mean(list(per_q.values()))), 4),
                "tune overlap@10": round(float(np.mean([per_q[q] for q in tune])), 4),
                "tune ndcg@10": ndcg(run, tune), "heldout ndcg@10": ndcg(run, heldout),
                "p50_ms": pct(ms, 50), "p95_ms": pct(ms, 95),
                "build_s": round(build_seconds, 1), "indexed_share": round(indexed_share, 4), "disk_mb": disk, "wal_mb": wal,
            })
        client.delete_collection(name)

    chosen = {}
    for config in {r["config"] for r in rows if r["config"] != "exact"}:
        candidates = [r for r in rows if r["config"] == config and r["tune overlap@10"] >= TARGET_OVERLAP]
        chosen[config] = min(candidates, key=lambda r: r["ef"])["ef"] if candidates else None
    return {"rows": rows, "chosen_ef": chosen, "target_overlap": TARGET_OVERLAP,
            "questions": {"tune": len(tune), "heldout": len(heldout)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset")
    parser.add_argument("--subset", required=True)
    parser.add_argument("--url", default="http://localhost:6333")
    parser.add_argument("--qdrant-dir", type=Path, help="start a local Qdrant server here if needed")
    parser.add_argument("--force", action="store_true", help="rerun even if a saved result matches")
    args = parser.parse_args()

    base = dataset_dir(args.dataset)
    d = base / "embeddings" / args.subset / MODEL
    out = base / "results" / args.subset / "stage5_hnsw.json"
    inputs = {
        "passages_sha256": json.loads((d / "info.json").read_text())["passages_sha256"],
        "model": MODEL, "qdrant_version": QDRANT_VERSION, "qdrant_build": "x86_64-linux-musl", "disk": "settled", "configs": CONFIGS, "ef_values": EF_VALUES,
        "ef_construct": EF_CONSTRUCT, "k": K, "target_overlap": TARGET_OVERLAP, "n_tune": N_TUNE,
    }
    result = None if args.force else results.load_if_fresh(out, inputs)
    if result:
        print("saved result matches these vectors and settings; not rerun (use --force)")
    else:
        result = run_sweep(args, base, d, out, inputs)
    print_table(result)
    print(f"results: {out}")


def run_sweep(args, base, d, out, inputs) -> dict:
    passages, queries = np.load(d / "passages.npy"), np.load(d / "queries.npy")
    passage_ids = (d / "passage_ids.txt").read_text().split()
    query_ids = (d / "query_ids.txt").read_text().split()
    qrels = load_qrels(base / load_manifest(args.dataset)["files"]["qrels-dev"]["path"])

    storage, server = None, None
    if args.qdrant_dir:
        server = start_server(args.qdrant_dir)
        storage = args.qdrant_dir / "storage"
    try:
        client = QdrantClient(url=args.url, prefer_grpc=True, timeout=120)
        result = sweep(client, passages, queries, passage_ids, query_ids, qrels, storage=storage)
    finally:
        # A server left running keeps a notebook's `!` cell from finishing.
        if server:
            server.terminate()
            server.wait(timeout=60)
    return results.save(out, inputs, {"dataset": args.dataset, "subset": args.subset, **result})


def print_table(result: dict) -> None:
    cols = ["config", "ef", "overlap@10", "heldout ndcg@10", "p50_ms", "p95_ms", "build_s", "indexed_share", "disk_mb", "wal_mb"]
    print("".join(f"{c:>18}" for c in cols))
    for r in result["rows"]:
        print("".join(f"{str(r[c]):>18}" for c in cols))
    print("chosen ef (smallest with tuning overlap@10 >=", TARGET_OVERLAP, "):", result["chosen_ef"])


if __name__ == "__main__":
    main()

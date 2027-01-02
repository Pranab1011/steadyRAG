"""Load phase 1's documents for serving, and time their search on each GPU.

Where things go (the live Wikipedia app uses neither):
- chunks, keyword index and pictures: the Volume `steadyrag-data`, under /ohr-bench;
- vectors: Qdrant Cloud, a documents_<hash> collection behind the alias `documents`. They
  were embedded in phase 1 and are on the Volume `steadyrag-phase1`, so nothing is embedded
  again. Their file is named after the texts and settings, so other texts can't match it.

`load` checks every uploaded file against the local manifest before it touches Qdrant, and
running it again is safe (steadyrag.search.reindex).

`time_gpus` runs the service's own search, one question at a time, on a T4, an L4 and an A10
side by side, and compares the results with phase 1's saved ranking. Each GPU asks questions
for at most ASK_S and returns what it has; a GPU that Modal can't supply within WAIT_S is skipped.

Usage (from the repo root):
  python -m steadyrag.service.build_documents
  modal run deploy/modal_documents.py::load
  modal run deploy/modal_documents.py::time_gpus [--questions 100]
"""

import json
import os
import time
from pathlib import Path

import modal

from steadyrag.search.pages import CROSS_ENCODER, EMBEDDER
from steadyrag.service.config import DOCUMENTS

NAME, CHUNKS = DOCUMENTS["dataset"], DOCUMENTS["subset"]
VECTORS_MAX_TOKENS = 1024  # the limit when they were embedded; every chunk is shorter, so 1,280 gives the same
ASK_S, TIME_LIMIT_S, WAIT_S = 200, 420, 480

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("sentence-transformers==6.3.0", "transformers==5.27.1", "torch==2.16.0", "ranx==0.3.21", "numpy",
                 "bm25s==0.3.17", "PyStemmer")
    .env({"HF_HOME": "/models"})
    .run_commands(*(f"hf download {m.hf_id} --revision {m.revision} --exclude 'onnx/*' --exclude 'imgs/*'"
                    for m in [EMBEDDER, CROSS_ENCODER]))  # up to here the same as modal_search.py, so it is already built
    .pip_install("qdrant-client>=1.13", "cachetools>=5", "tenacity>=8", "anthropic>=2")
    .env({"STEADYRAG_DATA_DIR": "/data", "STEADYRAG_KIND": "documents", "STEADYRAG_BACKUP_EMBEDDING": "0"})
    .add_local_python_source("steadyrag")
)
app = modal.App("steadyrag-documents-load", image=image)
data = modal.Volume.from_name("steadyrag-data")
phase1 = modal.Volume.from_name("steadyrag-phase1")
secret = modal.Secret.from_name("steadyrag")
TIMING = {"volumes": {"/data": data}, "secrets": [secret], "cpu": 4.0, "timeout": TIME_LIMIT_S,
          "max_containers": 1, "retries": 0}


@app.function(volumes={"/data": data, "/phase1": phase1}, secrets=[secret], memory=4096, timeout=1800, retries=0)
def load_index(manifest: dict[str, str]) -> dict:
    import numpy as np
    from qdrant_client import QdrantClient

    from steadyrag.search.pages import vectors_file
    from steadyrag.search.reindex import reindex
    from steadyrag.service.build_documents import changed
    from steadyrag.service.documents import chunks_file, load_chunks

    base = Path("/data") / NAME
    if bad := changed(base, manifest):
        raise RuntimeError(f"{len(bad)} files missing or damaged after the upload, e.g. {bad[:3]}")
    chunks = load_chunks(base, CHUNKS)
    file = vectors_file([c["text"] for c in chunks.values()], VECTORS_MAX_TOKENS)
    vectors = np.load(Path("/phase1/vectors") / file)
    client = QdrantClient(url=os.environ["STEADYRAG_QDRANT_URL"], api_key=os.environ["QDRANT_API_KEY"], timeout=120)
    before = {c.name: client.count(c.name).count for c in client.get_collections().collections}
    checksum = f"{manifest[str(chunks_file(base, CHUNKS).relative_to(base))]}:{file}"
    result = reindex(client, vectors, list(chunks), checksum, alias=DOCUMENTS["collection"])
    after = {c.name: client.count(c.name).count for c in client.get_collections().collections}
    aliases = {a.alias_name: a.collection_name for a in client.get_aliases().aliases}
    return {"files_checked": len(manifest), "vectors": file, **result, "before": before, "after": after, "aliases": aliases}


def search_all(questions: list[dict]) -> dict:
    import torch

    from steadyrag.datasets import dataset_dir
    from steadyrag.service.config import Settings
    from steadyrag.service.reliability import Faults
    from steadyrag.service.retrieval import load_retriever

    settings = Settings.from_env()
    started = time.perf_counter()
    retriever = load_retriever(settings, dataset_dir(settings.dataset), None, Faults({}))
    load_s = time.perf_counter() - started
    gpu = torch.cuda.get_device_name()
    print(f"{gpu}: loaded and warmed up in {load_s:.0f} s", flush=True)
    rows, asking = [], time.perf_counter()
    for q in questions:
        if time.perf_counter() - asking > ASK_S:
            break
        started = time.perf_counter()
        found = retriever.retrieve(q["question"], use_cache=False, k=settings.rerank_depth)
        rows.append({"id": q["id"], "ranked": [p["docid"] for p in found.passages],
                     "timings_ms": {**found.timings_ms, "total": round((time.perf_counter() - started) * 1000, 2)}})
        if len(rows) % 10 == 1:
            print(f"{gpu}: {len(rows)} done, last one {rows[-1]['timings_ms']}", flush=True)
    return {"gpu": gpu, "load_s": round(load_s, 1), "index_version": found.index_version,
            "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2), "rows": rows}


@app.function(gpu="T4", **TIMING)
def time_t4(questions: list[dict]) -> dict:
    return search_all(questions)


@app.function(gpu="L4", **TIMING)
def time_l4(questions: list[dict]) -> dict:
    return search_all(questions)


@app.function(gpu="A10", **TIMING)
def time_a10(questions: list[dict]) -> dict:
    return search_all(questions)


@app.local_entrypoint()
def load():
    from steadyrag.datasets import dataset_dir
    from steadyrag.service.build_documents import changed, manifest_file

    base = dataset_dir(NAME)
    manifest = json.loads(manifest_file(base, CHUNKS).read_text())
    if bad := changed(base, manifest):
        raise SystemExit(f"{len(bad)} local files don't match the manifest; build them again")
    started = time.perf_counter()
    with data.batch_upload(force=True) as batch:
        for file in manifest:
            batch.put_file(base / file, f"/{NAME}/{file}")
    print(f"uploaded {len(manifest)} files in {time.perf_counter() - started:.0f} s", flush=True)
    result = load_index.remote(manifest)
    (base / "results" / CHUNKS / "load.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def summary(result: dict, offline: dict[str, list[str]]) -> dict:
    from steadyrag.service.client import percentiles

    rows = result["rows"]
    steps = {s: percentiles([r["timings_ms"][s] for r in rows], (50, 95)) for s in rows[0]["timings_ms"]}
    same = lambda k: round(sum(len(set(r["ranked"][:k]) & set(offline[r["id"]][:k])) / k for r in rows) / len(rows), 4)
    return {k: v for k, v in result.items() if k != "rows"} | {
        "questions": len(rows), "ms": steps,
        "same_first": sum(r["ranked"][0] == offline[r["id"]][0] for r in rows), "overlap@5": same(5), "overlap@50": same(50)}


@app.local_entrypoint()
def time_gpus(questions: int = 100):
    from steadyrag.datasets import dataset_dir
    from steadyrag.datasets.ohrbench import load_jsonl

    base = dataset_dir(NAME)
    asked = [{"id": q["id"], "question": q["question"]} for q in load_jsonl(base / "goldset" / "gold.jsonl")
             if q["split"] == "tune"][:questions]
    offline = json.loads((base / "results" / CHUNKS / "runs.json").read_text())["runs"]["hybrid + rerank"]
    calls = {gpu: fn.spawn(asked) for gpu, fn in {"T4": time_t4, "L4": time_l4, "A10": time_a10}.items()}
    results, started = {}, time.perf_counter()
    for gpu, call in calls.items():
        try:
            results[gpu] = call.get(timeout=max(1, WAIT_S - (time.perf_counter() - started)))
        except Exception as error:  # one GPU failing doesn't lose the others' results
            call.cancel(terminate_containers=True)
            print(f"{gpu} failed: {type(error).__name__}: {error}")
            continue
        print(gpu, json.dumps(summary(results[gpu], offline)), flush=True)
    (base / "results" / CHUNKS / "gpu_timing.json").write_text(json.dumps(results) + "\n")

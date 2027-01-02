"""Run phase 1's search (steadyrag.search.pages) for one set of chunks on a Modal GPU.

A short job, not a service: a container starts, embeds, searches, reranks, hands back the
ranked lists and stops. It runs detached and the result is collected by a second command in
short calls, so a dropped connection costs nothing: run the second command again. Chunks and questions travel as arguments. Vectors are kept on the
Volume `steadyrag-phase1`, so a rerun on the same chunks skips the embedding.

It takes an L4 if one is free, else an A10 or a T4; runs.json names the one used. One
container, no automatic retries and a 30-minute limit, so a stuck job can't keep billing.

Usage (from the repo root):
  modal run --detach deploy/modal_search.py --chunks stored-text-fixed512-64 [--limit 10] [--split tune]
  python deploy/modal_search.py stored-text-fixed512-64      # wait for it and save the result
--split asks only that half's questions, and of those only the ones whose pages are all in
the chunks: for tests on part of the collection. It saves the ranked lists without scores.
--limit tries the first N questions against the first 200 chunks and saves nothing.
"""

import json
import sys
import time
from pathlib import Path

import modal

from steadyrag.search.pages import CROSS_ENCODER, EMBEDDER

MODELS = [EMBEDDER, CROSS_ENCODER]
HF_HOME = "/models"
GPUS = ["L4", "A10", "T4"]  # whichever is free, in this order
PACKAGES = ["sentence-transformers==6.3.0", "transformers==5.27.1", "torch==2.16.0", "ranx==0.3.21", "numpy", "bm25s==0.3.17", "PyStemmer"]


image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(*PACKAGES)
    .env({"HF_HOME": HF_HOME})
    .run_commands(
        *(f"hf download {m.hf_id} --revision {m.revision} --exclude 'onnx/*' --exclude 'imgs/*'" for m in MODELS)
    )
    .add_local_python_source("steadyrag")  # last, so a code change doesn't download the models again
)
app = modal.App("steadyrag-phase1", image=image)
volume = modal.Volume.from_name("steadyrag-phase1", create_if_missing=True)


@app.function(gpu=GPUS, volumes={"/cache": volume}, timeout=1800, max_containers=1, retries=0)
def search(chunks: list[dict], questions: list[dict], bm25_run: dict) -> dict:
    import torch

    from steadyrag.search.pages import gpu_search

    started = time.perf_counter()
    result = gpu_search(chunks, questions, bm25_run, Path("/cache/vectors"))
    volume.commit()
    return {**result, "gpu": torch.cuda.get_device_name(), "total_seconds": round(time.perf_counter() - started, 1),
            "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}


@app.local_entrypoint()
def main(chunks: str, limit: int = 0, split: str = ""):
    from steadyrag.search.pages import bm25_search, load_inputs

    rows, questions, out = load_inputs(chunks)
    if split:
        present = {page for c in rows for page in c["pages"]}
        questions = [q for q in questions if q["split"] == split and present.issuperset(q["pages"])]
    if limit:
        rows, questions = rows[:200], questions[:limit]
    slim = [{"docid": c["docid"], "text": c["text"]} for c in rows]
    asked = [{"id": q["id"], "question": q["question"]} for q in questions]
    call = search.spawn(slim, asked, bm25_search(rows, questions))
    out.mkdir(parents=True, exist_ok=True)
    (out / "call.json").write_text(json.dumps({"id": call.object_id, "limit": limit, "split": split}) + "\n")
    print(f"started {call.object_id}")


def wait_for(call_id: str, minutes: int = 35) -> dict:
    """The call's result, asked for in 20-second calls; a lost connection is tried again."""
    from grpclib.exceptions import StreamTerminatedError

    give_up = time.monotonic() + minutes * 60
    while True:
        try:
            return modal.FunctionCall.from_id(call_id).get(timeout=20)
        except (modal.exception.FunctionTimeoutError, modal.exception.OutputExpiredError):
            raise
        except (TimeoutError, modal.exception.TimeoutError, modal.exception.ConnectionError, StreamTerminatedError, OSError):
            if time.monotonic() > give_up:
                raise


def collect(chunks: str):
    from steadyrag.search.pages import load_inputs, save_scores

    _, _, out = load_inputs(chunks)
    call = json.loads((out / "call.json").read_text())
    result = wait_for(call["id"])
    print({k: v for k, v in result.items() if k != "runs"})
    if call["limit"]:
        print({method: sum(map(len, run.values())) for method, run in result["runs"].items()})
        return
    (out / "runs.json").write_text(json.dumps({"chunks": chunks, "packages": PACKAGES, **result}) + "\n")
    if not call["split"]:
        save_scores(chunks)


if __name__ == "__main__":
    collect(sys.argv[1])

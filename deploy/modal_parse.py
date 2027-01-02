"""Compare PDF parsers on the 200 sample pages, on Modal. The full run is deploy/modal_parse_all.py.

- docling: one GPU container (T4 if free, else L4 or A10).
- unstructured: CPU containers with 4 cores each, up to 10 at once.

Each page is sent as its own one-page PDF, so both parsers see exactly the same input and
one bad page can't take others down. Pages that fail are saved as empty, with the error.
No automatic retries, and a time limit on every container.

Usage (from the repo root):
  modal run deploy/modal_parse.py --parser docling [--limit 6]
  modal run deploy/modal_parse.py --parser unstructured [--limit 6]
--limit takes pages spread over the sample and saves them under <parser>-trial.
"""

import json
import time

import modal

GPUS = ["T4", "L4", "A10"]
CORES = 4
BATCH = 10  # pages per unstructured call
SYSTEM_LIBRARIES = ["libgl1", "libglib2.0-0"]


def download_unstructured_models():
    from unstructured_inference.models.base import get_model
    from unstructured_inference.models.tables import load_agent

    get_model("yolox")
    load_agent()


docling_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install(*SYSTEM_LIBRARIES)
    .pip_install("docling[onnxruntime]==2.159.2", "rapidocr==3.10.1", "onnxruntime-gpu==1.32.0", "torch==2.16.0",
                 "nvidia-curand==10.*")  # ONNX Runtime's CUDA part needs it, and torch doesn't bring it
    .add_local_python_source("steadyrag")
)
unstructured_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install(*SYSTEM_LIBRARIES, "poppler-utils", "tesseract-ocr", "libmagic1")
    .pip_install("unstructured[pdf]==0.27.40", "unstructured-inference==1.6.19", "torch==2.16.0")
    .env({"OMP_THREAD_LIMIT": "1"})  # Tesseract's own advice: its threads slow small jobs down
    .run_function(download_unstructured_models)
    .add_local_python_source("steadyrag")
)
app = modal.App("steadyrag-phase1")


def parse_each(pdfs: list[bytes], parse) -> list[dict]:
    rows = []
    for pdf in pdfs:
        started = time.perf_counter()
        try:
            row = parse(pdf)
        except Exception as e:
            row = {"text": "", "tables": [], "pictures": [], "error": f"{type(e).__name__}: {e}"[:500]}
        rows.append({**row, "seconds": round(time.perf_counter() - started, 2)})
    return rows


def ocr_devices() -> list[str]:
    """Where the loaded OCR models really run: ONNX Runtime falls back to the CPU without an error."""
    import gc

    import onnxruntime

    return sorted({o.get_providers()[0] for o in gc.get_objects() if isinstance(o, onnxruntime.InferenceSession)})


@app.function(image=docling_image, gpu=GPUS, cpu=4, memory=16384, timeout=1800, max_containers=1, retries=0)
def docling(pdfs: list[bytes]) -> dict:
    import onnxruntime
    import torch

    from steadyrag.parsing.docling_parser import build_converter, parse

    onnxruntime.preload_dlls()  # the CUDA libraries that come with torch
    started = time.perf_counter()
    converter = build_converter()
    loaded = time.perf_counter() - started
    rows = parse_each(pdfs, lambda pdf: parse(converter, pdf)[0])
    return {"rows": rows, "machine": torch.cuda.get_device_name(), "load_seconds": round(loaded, 1),
            "ocr_devices": ocr_devices()}


@app.function(image=unstructured_image, cpu=CORES, memory=8192, timeout=1200, max_containers=10, retries=0)
def unstructured(pdfs: list[bytes]) -> dict:
    from steadyrag.parsing.unstructured_parser import parse_page

    return {"rows": parse_each(pdfs, parse_page), "machine": f"{CORES} CPU cores"}


@app.local_entrypoint()
def main(parser: str, limit: int = 0):
    from steadyrag.datasets.ohrbench import load_jsonl, write_jsonl
    from steadyrag.parsing.sample import SAMPLE_DIR, one_page_pdf

    sample = load_jsonl(SAMPLE_DIR / "pages.jsonl")
    if limit:
        sample = sample[:: len(sample) // limit][:limit]
    pdfs = [one_page_pdf(p["doc"], p["page"]) for p in sample]
    started = time.perf_counter()
    if parser == "docling":
        results = [docling.remote(pdfs)]
    elif parser == "unstructured":
        results = list(unstructured.map([pdfs[i : i + BATCH] for i in range(0, len(pdfs), BATCH)]))
    else:
        raise SystemExit("--parser must be docling or unstructured")
    rows = [{"page_id": p["page_id"], **row} for p, row in zip(sample, (r for res in results for r in res["rows"]), strict=True)]
    out = SAMPLE_DIR / (f"{parser}-trial" if limit else parser)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "pages.jsonl", rows)
    seconds = [r["seconds"] for r in rows]
    info = {"parser": parser, "pages": len(rows), "errors": sum("error" in r for r in rows),
            "machine": sorted({r["machine"] for r in results}), "load_seconds": results[0].get("load_seconds"),
            "ocr_devices": results[0].get("ocr_devices"),
            "wall_seconds": round(time.perf_counter() - started, 1), "parse_seconds": round(sum(seconds), 1),
            "median_page_seconds": sorted(seconds)[len(seconds) // 2], "slowest_page_seconds": max(seconds)}
    (out / "info.json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps(info))
    for r in rows:
        if "error" in r:
            print(r["page_id"], r["error"][:300])

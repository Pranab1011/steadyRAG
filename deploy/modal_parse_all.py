"""Parse the whole collection on Modal: text for pages without any, and crops of pictures and tables.

What each page gets is decided in steadyrag.parsing.batches. Everything is kept on the
Volume `steadyrag-phase1`:
  pdfs/                       the documents, downloaded from the pinned source and verified
  parsing/batches/<id>.json   one file per finished batch, a row per page
  parsing/crops/<doc>/        PNG crops, named <page>-picture-<n>.png or <page>-table-<n>.png
  parsing/status.json         written when a run ends

Made to run while the laptop is off: deployed, started with spawn, and steered by a function
on Modal, not by the laptop. Finished batches are skipped, so starting again continues. Once
the estimated spend reaches the cap, no further batch is parsed. No automatic retries.

Usage (from the repo root):
  modal run deploy/modal_parse_all.py::fetch                 # PDFs to the Volume, once
  modal run deploy/modal_parse_all.py::trial [--batches 3]   # the first batches, about 100 pages
  modal deploy deploy/modal_parse_all.py                     # then, for the full run:
  python deploy/modal_parse_all.py                           # starts it and returns at once
"""

import json
import time
from pathlib import Path

import modal

MAX_USD = 3.0
MAX_CONTAINERS = 4
CORES, MEMORY_GIB = 4, 16
# Modal's prices per second on 1 Jan 2027: GPU, CPU core, GiB of memory.
GPU_USD = {"T4": 0.000150, "L4": 0.000206}
MACHINE_USD = CORES * 0.0000131 + MEMORY_GIB * 0.00000222

CACHE = Path("/cache")
OUT = CACHE / "parsing"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("docling[onnxruntime]==2.159.2", "rapidocr==3.10.1", "onnxruntime-gpu==1.32.0", "torch==2.16.0",
                 "nvidia-curand==10.*", "pypdfium2")  # curand: ONNX Runtime's CUDA part needs it
    .add_local_python_source("steadyrag")
)
app = modal.App("steadyrag-parsing", image=image)
volume = modal.Volume.from_name("steadyrag-phase1", create_if_missing=True)
spend = modal.Dict.from_name("steadyrag-parsing-spend", create_if_missing=True)


@app.function(volumes={"/cache": volume}, timeout=1800, memory=2048)
def fetch_pdfs(url: str, sha256: str) -> dict:
    import hashlib
    import urllib.request
    import zipfile

    marker = CACHE / "pdfs" / "verified.json"
    if marker.exists() and json.loads(marker.read_text())["sha256"] == sha256:
        return json.loads(marker.read_text())
    digest, archive = hashlib.sha256(), Path("/tmp/pdfs.zip")
    with urllib.request.urlopen(url) as response, archive.open("wb") as out:
        while block := response.read(1 << 22):
            digest.update(block)
            out.write(block)
    if digest.hexdigest() != sha256:
        raise RuntimeError(f"checksum differs: {digest.hexdigest()}")
    with zipfile.ZipFile(archive) as z:
        names = [n for n in z.namelist() if n.endswith(".pdf")]
        z.extractall(CACHE / "pdfs", members=names)
    info = {"sha256": sha256, "bytes": archive.stat().st_size, "pdfs": len(names)}
    marker.write_text(json.dumps(info))
    volume.commit()
    return info


def spent_usd() -> float:
    return sum(spend.values())


@app.function(gpu=list(GPU_USD), cpu=CORES, memory=MEMORY_GIB * 1024, volumes={"/cache": volume},
              timeout=1800, max_containers=MAX_CONTAINERS, retries=0)
def parse_batch(batch: dict, max_usd: float) -> dict:
    """Parse one batch, save its rows and crops, and return a summary."""
    started = time.perf_counter()
    if spent_usd() >= max_usd:
        return {"id": batch["id"], "skipped": "spending cap reached"}

    import gc
    import io

    import onnxruntime
    import pypdfium2 as pdfium
    import torch

    from steadyrag.parsing.crops import crop_page
    from steadyrag.parsing.docling_parser import build_converter, parse

    onnxruntime.preload_dlls()
    full = batch["mode"] == "full"
    converter = build_converter(layout_only=not full)
    loaded = time.perf_counter()
    rows, crops_saved = [], 0
    for unit in batch["units"]:
        source = pdfium.PdfDocument(str(CACHE / "pdfs" / f"{unit['doc']}.pdf"))
        part, buffer = pdfium.PdfDocument.new(), io.BytesIO()
        part.import_pages(source, unit["pages"])
        part.save(buffer)
        unit_started = time.perf_counter()
        try:
            parsed = parse(converter, buffer.getvalue())
            if len(parsed) != len(unit["pages"]):
                raise RuntimeError(f"{len(parsed)} pages back for {len(unit['pages'])}")
        except Exception as e:
            rows += [{"page_id": f"{unit['doc']}#{n}", "mode": batch["mode"], "error": f"{type(e).__name__}: {e}"[:500]}
                     for n in unit["pages"]]
            continue
        seconds = round((time.perf_counter() - unit_started) / len(parsed), 3)
        folder = OUT / "crops" / unit["doc"]
        for n, page in zip(unit["pages"], parsed):
            files, counts = [], {"picture": 0, "table": 0}
            for crop in crop_page(source[n], page["pictures"], page["table_boxes"]):
                folder.mkdir(parents=True, exist_ok=True)
                name = f"{n}-{crop['kind']}-{counts[crop['kind']]}.png"
                counts[crop["kind"]] += 1
                (folder / name).write_bytes(crop["png"])
                files.append({"file": f"{unit['doc']}/{name}", "kind": crop["kind"], "box": crop["box"]})
            crops_saved += len(files)
            row = {"page_id": f"{unit['doc']}#{n}", "mode": batch["mode"], "crops": files, "seconds": seconds}
            if full:
                row |= {"text": page["text"], "tables": page["tables"], "ocr_score": page["ocr_score"]}
            rows.append(row)
    path = OUT / "batches" / f"{batch['id']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    gpu = torch.cuda.get_device_name()
    seconds = time.perf_counter() - started
    usd = seconds * (MACHINE_USD + next((v for k, v in GPU_USD.items() if k in gpu), max(GPU_USD.values())))
    info = {"id": batch["id"], "pages": len(rows), "errors": sum("error" in r for r in rows), "crops": crops_saved,
            "seconds": round(seconds, 1), "load_seconds": round(loaded - started, 1), "usd": round(usd, 5), "gpu": gpu,
            "ocr_devices": sorted({o.get_providers()[0] for o in gc.get_objects() if type(o) is onnxruntime.InferenceSession})}
    path.write_text(json.dumps({"info": info, "rows": rows}, ensure_ascii=False))
    volume.commit()
    spend[batch["id"]] = usd
    return info


@app.function(volumes={"/cache": volume}, timeout=3 * 3600, max_containers=1, retries=0)
def run_batches(batches: list[dict], max_usd: float = MAX_USD) -> dict:
    """Send every unfinished batch to the GPU containers and write a status file at the end."""
    volume.reload()
    todo = [b for b in batches if not (OUT / "batches" / f"{b['id']}.json").exists()]
    print(f"{len(batches) - len(todo)} batches already done, {len(todo)} to do; spent so far {spent_usd():.2f} USD")
    done, failed, skipped = [], [], []
    results = parse_batch.map(todo, kwargs={"max_usd": max_usd}, return_exceptions=True)
    for batch, result in zip(todo, results):
        if isinstance(result, Exception):
            failed.append({"id": batch["id"], "error": repr(result)[:300]})
        elif "skipped" in result:
            skipped.append(batch["id"])
        else:
            done.append(result)
        print(result, flush=True)
    status = {"batches": len(batches), "done_now": done, "failed": failed, "skipped": skipped, "spent_usd": round(spent_usd(), 3)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "status.json").write_text(json.dumps(status, indent=1))
    volume.commit()
    return status


def plan() -> list[dict]:
    from steadyrag.datasets import dataset_dir
    from steadyrag.datasets.ohrbench import NAME, load_jsonl
    from steadyrag.parsing.batches import make_batches

    return make_batches(load_jsonl(dataset_dir(NAME) / "processed" / "pages.jsonl"))


@app.local_entrypoint()
def fetch():
    from steadyrag.datasets import load_manifest
    from steadyrag.datasets.ohrbench import NAME

    source = load_manifest(NAME)["files"]["pdfs"]
    print(fetch_pdfs.remote(source["url"], source["sha256"]))


@app.local_entrypoint()
def trial(batches: int = 3):
    print(json.dumps(run_batches.remote(plan()[:batches]), indent=1))


if __name__ == "__main__":
    call = modal.Function.from_name("steadyrag-parsing", "run_batches").spawn(plan())
    print(f"started on Modal: {call.object_id}")

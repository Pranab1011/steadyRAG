"""Collect the files the document service reads, ready to upload (deploy/modal_documents.py).

In data/ohr-bench/, next to the chunks:
- indexes/<chunks>/bm25: the keyword index, built once here instead of at every start;
- pictures/served/<file>: the picture behind each picture description, cut and scaled exactly
  as the describing and the answering model saw it in phase 1;
- indexes/<chunks>/manifest.json: the SHA-256 of every file, checked again after the upload.

Pictures already cut are kept, so a rerun only adds what is missing.

Usage: python -m steadyrag.service.build_documents
"""

import hashlib
import json
from pathlib import Path

from steadyrag.datasets import dataset_dir
from steadyrag.datasets.ohrbench import NAME, load_jsonl
from steadyrag.pictures import cut_all
from steadyrag.search.bm25 import BM25Index
from steadyrag.service.documents import CHUNKS, chunks_file, pictures_dir

BLOCK = 200  # pictures held in memory at a time


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest_file(base: Path, name: str) -> Path:
    return base / "indexes" / name / "manifest.json"


def cut_pictures(base: Path, wanted: set[str], crops: list[dict]) -> None:
    folder = pictures_dir(base)
    todo = [c for c in crops if c["file"] in wanted and not (folder / c["file"]).exists()]
    for i in range(0, len(todo), BLOCK):
        block = todo[i : i + BLOCK]
        for crop, png in zip(block, cut_all(block)):
            path = folder / crop["file"]
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_suffix(".partial")  # a stopped run never leaves half a picture
            partial.write_bytes(png)
            partial.rename(path)


def build(base: Path, name: str) -> dict[str, str]:
    chunks = load_jsonl(chunks_file(base, name))
    pictures = {c["picture"] for c in chunks if "picture" in c}
    cut_pictures(base, pictures, load_jsonl(base / "parsed" / "stored-docling" / "crops.jsonl"))

    index = base / "indexes" / name / "bm25"
    BM25Index.build([{"docid": c["docid"], "title": "", "text": c["text"]} for c in chunks]).save(
        index, {"passages_sha256": sha256(chunks_file(base, name))})
    files = [chunks_file(base, name), *(p for p in index.rglob("*") if p.is_file()),
             *(pictures_dir(base) / p for p in pictures)]
    manifest = {str(p.relative_to(base)): sha256(p) for p in sorted(files)}
    manifest_file(base, name).write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def changed(base: Path, manifest: dict[str, str]) -> list[str]:
    """Files that are missing or differ from the manifest."""
    return [f for f, digest in manifest.items() if not (base / f).exists() or sha256(base / f) != digest]


if __name__ == "__main__":
    root = dataset_dir(NAME)
    files = build(root, CHUNKS)
    size = sum((root / f).stat().st_size for f in files)
    print(f"{len(files)} files, {size / 1e6:.0f} MB; {sum(f.startswith('pictures/') for f in files)} pictures")

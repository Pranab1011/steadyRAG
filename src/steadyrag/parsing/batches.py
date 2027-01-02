"""Split the collection into batches for the full parsing run.

Two kinds of work:
- "full":   pages without stored text. Docling reads them (OCR, tables) and finds pictures.
- "layout": all other pages. Their stored text is kept; only the layout model runs, to find
            pictures and tables to crop.

A batch is a list of units, a unit is some pages of one document. Full pages go one per
unit, as in the parser comparison; layout pages of a document go together, which is faster.
Units are shuffled with a fixed seed, so the batches are the same every time and the first
few already hold a mix of documents. Batch IDs are file names: a finished batch is skipped.
"""

import random
import zlib
from collections import defaultdict

BATCH_PAGES = 33


def pack(units: list[dict], size: int) -> list[list[dict]]:
    batches, room = [], 0
    for unit in units:
        if len(unit["pages"]) > room:
            batches.append([])
            room = size
        batches[-1].append(unit)
        room -= len(unit["pages"])
    return batches


def make_batches(pages: list[dict], size: int = BATCH_PAGES, seed: int = 0) -> list[dict]:
    """{"id", "mode", "units": [{"doc", "pages"}]}; full and layout batches alternate at the start."""
    by_doc, full = defaultdict(list), []
    for p in pages:
        if p["kind"] == "no-text":
            full.append({"doc": p["doc"], "pages": [p["page"]]})
        else:
            by_doc[p["doc"]].append(p["page"])
    layout = [{"doc": d, "pages": ns[i : i + size]} for d, ns in by_doc.items() for i in range(0, len(ns), size)]
    out = {}
    for mode, units in (("full", full), ("layout", layout)):
        random.Random(seed).shuffle(units)
        out[mode] = [
            {"id": f"{mode}-{n:03}-{zlib.crc32(repr(b).encode()):08x}", "mode": mode, "units": b}
            for n, b in enumerate(pack(units, size))
        ]
    return out["full"][:1] + out["layout"][:2] + out["full"][1:] + out["layout"][2:]


def count_pages(batch: dict) -> int:
    return sum(len(u["pages"]) for u in batch["units"])

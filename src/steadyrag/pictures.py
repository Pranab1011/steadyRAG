"""Describe cropped pictures with Haiku, so that search, which works on text, can find them.

For each picture Haiku gives its type, whether it says something a reader might look up, and
a description. Logos, signatures and decoration come back as not useful and get no
description. It also sees the start of the page's own text, because a chart's subject is
often in the caption or the paragraph next to it.

Records are appended to a log as they arrive, so a rerun only asks about what is missing,
and a run stops at its spending limit. Pictures are cut again from the PDFs with the saved
boxes, which gives the same image as the crops kept on the Modal Volume.

Usage:
  python -m steadyrag.pictures                 # every picture, to data/ohr-bench/pictures/descriptions.jsonl
  python -m steadyrag.pictures --sample data/ohr-bench/pictures-test/sample.jsonl   # written next to the sample
"""

import argparse
import base64
import hashlib
import io
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from steadyrag.answer import cost_usd, load_records, send_all
from steadyrag.datasets import dataset_dir
from steadyrag.datasets.ohrbench import NAME, load_jsonl

MODEL = "claude-haiku-5-5"
EFFORT = "low"
MAX_TOKENS = 3000
MAX_USD = 1.5
WORKERS = 16
BLOCK = 200  # pictures cut and held in memory at a time
MAX_SIDE = 1200  # pixels; larger pictures are scaled down
PAGE_TEXT = 1500  # characters of the page's text sent along
TYPES = ["chart", "diagram", "map", "table", "text", "photo", "illustration", "logo_or_seal", "signature", "decoration"]

SYSTEM = """You describe pictures cut out of documents, so that a text search can find them. You get one picture and the start of the text of the page it was on.

useful: true if the picture holds information someone could look up: a chart, diagram, map, table, a figure, readable text, or a photo or illustration of something specific. false for logos, seals, signatures, decoration, and pictures that say nothing by themselves.

description, when useful is true:
- Start with what it shows and its subject, naming the company, place, product or study if the picture or the page text gives it.
- For a chart: the title, what the axes or slices are, the unit, and every value you can read, each with its label. Put "about" before a value you estimate from the height of a bar or a line.
- For a diagram, map or table: its parts and labels, and how they connect.
- For a photo or illustration: one or two sentences.
The page text is there only to tell you the names of things. Never repeat its other facts or numbers: every number in the description must be visible in the picture. Name only the categories that have a value; don't comment on empty ones. If something can't be read, leave it out. Plain sentences, no introduction, at most 250 words.

When useful is false, description is an empty string."""

SCHEMA = {
    "type": "object",
    "properties": {
        "type": {"type": "string", "enum": TYPES},
        "useful": {"type": "boolean"},
        "description": {"type": "string"},
    },
    "required": ["type", "useful", "description"],
    "additionalProperties": False,
}


def cut(crop: dict) -> bytes:
    """The picture as PNG, no side over MAX_SIDE."""
    import pypdfium2 as pdfium
    from PIL import Image

    from steadyrag.parsing.crops import crop_page

    doc, page = crop["page_id"].rsplit("#", 1)
    pdf = pdfium.PdfDocument(str(dataset_dir(NAME) / "raw" / "pdfs" / f"{doc}.pdf"))
    image = Image.open(io.BytesIO(crop_page(pdf[int(page)], [crop["box"]], [])[0]["png"]))
    image.thumbnail((MAX_SIDE, MAX_SIDE))
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


def cut_all(crops: list[dict]) -> list[bytes]:
    with ProcessPoolExecutor(4) as pool:  # processes, as PDFium can't be used from several threads
        return list(pool.map(cut, crops, chunksize=8))


def describe_one(client, crop: dict, png: bytes, page_text: str) -> dict:
    request = {
        "model": MODEL,
        "max_tokens": MAX_TOKENS,
        "system": SYSTEM,
        "messages": [{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": base64.b64encode(png).decode()}},
            {"type": "text", "text": f"<page_text>\n{page_text[:PAGE_TEXT]}\n</page_text>"},
        ]}],
        "output_config": {"effort": EFFORT, "format": {"type": "json_schema", "schema": SCHEMA}},
    }
    cost = 0.0
    for _ in range(2):  # a reply that fails the schema is asked once more
        response = client.messages.create(**request)
        cost += cost_usd(MODEL, response.usage.input_tokens, response.usage.output_tokens)
        if response.stop_reason != "schema_enforcement_failed":
            break
    out = {"id": crop["file"], "cost_usd": round(cost, 7),
           "tokens": [response.usage.input_tokens, response.usage.output_tokens]}
    if response.stop_reason != "end_turn":
        return {**out, "error": f"stop_reason {response.stop_reason}"}
    text = next((b.text for b in reversed(response.content) if b.type == "text"), "")
    try:
        return {**out, **json.loads(text)}
    except json.JSONDecodeError:
        return {**out, "error": "reply is not JSON"}


def describe(crops: list[dict], page_text: dict[str, str], log: Path, max_usd: float = MAX_USD, client=None) -> list[dict]:
    """Describe the crops that have no saved record yet; return every saved record."""
    settings = json.dumps([MODEL, EFFORT, MAX_TOKENS, MAX_SIDE, PAGE_TEXT, SYSTEM, SCHEMA], sort_keys=True)
    config = hashlib.sha256(settings.encode()).hexdigest()[:16]
    records = [r for r in load_records(log, config) if "error" not in r]
    done = {r["id"] for r in records}
    todo = [c for c in crops if c["file"] not in done]
    if todo:
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        print(f"{len(todo)} calls to {MODEL}, stops at ${max_usd}", flush=True)
        work = lambda job: {"config": config, **describe_one(client, *job, page_text[job[0]["page_id"]])}
        for i in range(0, len(todo), BLOCK):
            block = todo[i : i + BLOCK]
            send_all(list(zip(block, cut_all(block))), work, log, records, max_usd, WORKERS)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sample", type=Path)
    sample = parser.parse_args().sample
    parsed = dataset_dir(NAME) / "parsed" / "stored-docling"
    texts = {r["page_id"]: r["text"] for r in load_jsonl(parsed / "pages.jsonl")}
    crops = [c for c in load_jsonl(sample or parsed / "crops.jsonl") if c["kind"] == "picture"]
    out = sample.parent if sample else dataset_dir(NAME) / "pictures"
    records = describe(crops, texts, out / "descriptions.jsonl")
    good = [r for r in records if "error" not in r]
    print(f"{len(good)} described, {len(records) - len(good)} errors, {sum(r['useful'] for r in good)} useful; "
          f"{dict(Counter(r['type'] for r in good))}; ${sum(r['cost_usd'] for r in records):.4f}")


if __name__ == "__main__":
    main()

"""One text per page: the PDF's stored text where it has any, Docling's where it has none.

Also writes the list of crops, and the pages whose Docling text needs a second look:
- "failed":         Docling gave an error;
- "low confidence": the OCR's own score is under MIN_OCR_SCORE. On the 33 trial pages, all
                    those under it were read clearly less completely;
- "nothing read":   no text came out, yet the page isn't an even, blank surface.

Input: data/ohr-bench/parsed/docling-run/, copied from the Modal Volume:
  modal volume get steadyrag-phase1 parsing/batches data/ohr-bench/parsed/docling-run
The crops themselves stay on the Volume, under parsing/crops.

Output in data/ohr-bench/parsed/stored-docling/: pages.jsonl, crops.jsonl, review.jsonl

Usage: python -m steadyrag.parsing.combined
"""

import json
from collections import Counter

from steadyrag.datasets import dataset_dir
from steadyrag.datasets.ohrbench import NAME, load_jsonl, write_jsonl

PARSER = "stored-docling"
MIN_OCR_SCORE = 0.95
BLANK_SPREAD = 12  # standard deviation of grey levels (0 to 255) in the middle of the page


def combine(pages: list[dict], stored: dict[str, str], run: dict[str, dict]) -> list[dict]:
    """Rows {"page_id", "text", "source"} in the order of `pages`; every page must be in the run."""
    rows = []
    for p in pages:
        i = p["page_id"]
        if run[i]["mode"] == "full":
            rows.append({"page_id": i, "text": run[i].get("text", ""), "source": "docling"})
        else:
            rows.append({"page_id": i, "text": stored[i], "source": "stored"})
    return rows


def review_reason(row: dict, is_blank) -> str | None:
    if "error" in row:
        return "failed"
    if not row["text"].strip():
        return None if is_blank(row["page_id"]) else "nothing read"
    if row["ocr_score"] is not None and row["ocr_score"] < MIN_OCR_SCORE:
        return "low confidence"
    return None


def looks_blank(page_id: str) -> bool:
    import pypdfium2 as pdfium

    doc, page = page_id.rsplit("#", 1)
    pdf = pdfium.PdfDocument(str(dataset_dir(NAME) / "raw" / "pdfs" / f"{doc}.pdf"))
    image = pdf[int(page)].render(scale=0.5).to_pil().convert("L")
    w, h = image.size
    middle = image.crop((w // 10, h // 10, w - w // 10, h - h // 10))
    histogram, n = middle.histogram(), middle.width * middle.height
    mean = sum(v * c for v, c in enumerate(histogram)) / n
    return (sum(c * (v - mean) ** 2 for v, c in enumerate(histogram)) / n) ** 0.5 < BLANK_SPREAD


def main():
    root = dataset_dir(NAME)
    pages = load_jsonl(root / "processed" / "pages.jsonl")
    stored = {r["page_id"]: r["text"] for r in load_jsonl(root / "parsed" / "stored-text" / "pages.jsonl")}
    run = {r["page_id"]: r for f in sorted((root / "parsed" / "docling-run" / "batches").glob("*.json"))
           for r in json.loads(f.read_text())["rows"]}
    rows = combine(pages, stored, run)
    review = [{"page_id": i, "reason": reason, "ocr_score": r.get("ocr_score")}
              for i, r in run.items() if r["mode"] == "full" and (reason := review_reason(r, looks_blank))]
    crops = [{"page_id": i, **c} for i, r in run.items() for c in r.get("crops", [])]
    out = root / "parsed" / PARSER
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "pages.jsonl", rows)
    write_jsonl(out / "review.jsonl", sorted(review, key=lambda r: r["page_id"]))
    write_jsonl(out / "crops.jsonl", crops)
    print(f"{len(rows)} pages, {dict(Counter(r['source'] for r in rows))}, {sum(not r['text'].strip() for r in rows)} empty; "
          f"{len(crops)} crops; to review: {dict(Counter(r['reason'] for r in review))}")


if __name__ == "__main__":
    main()

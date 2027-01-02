"""Turn the OHR-Bench download into a page table and a question table.

Writes two files to data/ohr-bench/processed/:
- pages.jsonl:     one row per PDF page, with the human-checked reference text and
                   what the PDF itself holds (stored text, largest image);
- questions.jsonl: one row per question, linked to the IDs of its evidence pages.

A page ID is '<document>#<page>', e.g. 'finance/JPMORGAN_2021Q1_10Q#24', counting from 0.

Page kinds, from the PDF alone:
- digital:         text is stored in the file;
- text-over-image: text is stored, over an image covering most of the page. Usually a
                   scan somebody already ran OCR on, sometimes a slide background;
- sparse:          a few stored characters only;
- no-text:         nothing useful stored, so the page needs OCR.

Usage (after fetching and unzipping pdfs.zip into data/ohr-bench/raw/pdfs):
  python -m steadyrag.datasets.ohrbench
"""

import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from steadyrag.datasets import dataset_dir, load_manifest

NAME = "ohr-bench"
NO_TEXT_BELOW = 20  # stored characters, not counting whitespace
SPARSE_BELOW = 100
FULL_PAGE_IMAGE = 0.8  # share of the page covered by its largest image


def page_id(doc: str, page: int) -> str:
    return f"{doc}#{page}"


def page_kind(stored_chars: int, image_share: float) -> str:
    if stored_chars < NO_TEXT_BELOW:
        return "no-text"
    if stored_chars < SPARSE_BELOW:
        return "sparse"
    return "text-over-image" if image_share > FULL_PAGE_IMAGE else "digital"


def count_chars(text: str) -> int:
    return sum(not c.isspace() for c in text)


def inspect_pdf(path: Path) -> list[dict]:
    """Stored characters and largest-image share for each page of one PDF."""
    import pypdfium2 as pdfium
    import pypdfium2.raw as pdfium_c

    rows = []
    pdf = pdfium.PdfDocument(str(path))
    for page in pdf:
        width, height = page.get_size()
        largest = 0.0
        for image in page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_IMAGE], max_depth=3):
            left, bottom, right, top = image.get_pos()
            w = min(right, width) - max(left, 0)
            h = min(top, height) - max(bottom, 0)
            largest = max(largest, max(w, 0) * max(h, 0) / (width * height))
        text = page.get_textpage().get_text_bounded()
        rows.append({"stored_chars": count_chars(text), "image_share": round(largest, 3)})
    pdf.close()
    return rows


def link_questions(raw: list[dict], known_pages: set[str]) -> tuple[list[dict], list[str]]:
    """Return (questions with evidence page IDs, IDs of questions whose pages are missing)."""
    questions, dropped = [], []
    for q in raw:
        numbers = q["evidence_page_no"]
        numbers = numbers if isinstance(numbers, list) else [numbers]
        pages = list(dict.fromkeys(page_id(q["doc_name"], n) for n in numbers))
        evidence = q["evidence_context"]
        if not pages or not known_pages.issuperset(pages):
            dropped.append(q["ID"])
            continue
        questions.append(
            {
                "id": q["ID"],
                "question": q["questions"],
                "answer": q["answers"],
                "type": q["evidence_source"],
                "answer_form": q["answer_form"],
                "domain": q["doc_type"],
                "evidence": evidence if isinstance(evidence, list) else [evidence],
                "pages": pages,
            }
        )
    return questions, dropped


def page_qrels(questions: list[dict]) -> dict[str, dict[str, int]]:
    """Relevance labels for evaluate_run: every evidence page counts 1."""
    return {q["id"]: {p: 1 for p in q["pages"]} for q in questions}


def load_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write_jsonl(path: Path, rows: list[dict]):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    import pyarrow.parquet as pq

    manifest = load_manifest(NAME)
    broken = set(manifest["known_issues"]["broken_reference"])
    root = dataset_dir(NAME)
    table = pq.read_table(
        root / manifest["files"]["pages"]["path"], columns=["domain", "doc_name", "page_idx", "gt_text"]
    ).to_pylist()

    docs = sorted({r["doc_name"] for r in table})
    with ProcessPoolExecutor(6) as pool:
        paths = [root / "raw" / "pdfs" / f"{d}.pdf" for d in docs]
        inspected = dict(zip(docs, pool.map(inspect_pdf, paths, chunksize=8)))

    table.sort(key=lambda r: (r["doc_name"], r["page_idx"]))
    pages = []
    for r in table:
        pid = page_id(r["doc_name"], r["page_idx"])
        found = inspected[r["doc_name"]][r["page_idx"]]
        pages.append(
            {
                "page_id": pid,
                "doc": r["doc_name"],
                "page": r["page_idx"],
                "domain": r["domain"],
                "kind": page_kind(**found),
                **found,
                "reference_ok": pid not in broken,
                "reference": "" if pid in broken else r["gt_text"],
            }
        )
    pdf_pages = sum(len(rows) for rows in inspected.values())
    if pdf_pages != len(pages):
        raise ValueError(f"the PDFs hold {pdf_pages} pages but the page table has {len(pages)}")

    raw = json.loads((root / manifest["files"]["questions"]["path"]).read_text(encoding="utf-8"))
    questions, dropped = link_questions(raw, {p["page_id"] for p in pages})

    out = root / "processed"
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "pages.jsonl", pages)
    write_jsonl(out / "questions.jsonl", questions)

    kind_of = {p["page_id"]: p["kind"] for p in pages}
    info = {
        "documents": len(docs),
        "pages": len(pages),
        "page_kinds": Counter(p["kind"] for p in pages),
        "questions": len(questions),
        "questions_dropped_missing_document": len(dropped),
        "question_types": Counter(q["type"] for q in questions),
        "questions_on_several_pages": sum(len(q["pages"]) > 1 for q in questions),
        "questions_with_a_no_text_page": sum(
            any(kind_of[p] == "no-text" for p in q["pages"]) for q in questions
        ),
    }
    (out / "build_info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()

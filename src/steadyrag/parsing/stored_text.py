"""Phase 1, stage 3: the simplest parser, reading only the text stored in each PDF.

No layout model, no OCR, no table handling. A scanned page comes back empty, and a table
comes back as loose words in whatever order the file holds them. That is the point: it is
the baseline the real parsers of stage 4 have to beat.

Usage: python -m steadyrag.parsing.stored_text
"""

import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from steadyrag.datasets import dataset_dir
from steadyrag.datasets.ohrbench import NAME, load_jsonl, page_id, write_jsonl

PARSER = "stored-text"


def clean(text: str) -> str:
    """Plain newlines, no control characters, and words split at a line end joined again.

    PDFium puts \\x02 where a word was hyphenated across two lines ("ille\\x02gal").
    """
    text = re.sub(r"(?<=\w)\x02(?=\w)", "", text.replace("\r\n", "\n"))
    return re.sub(r"[\x00-\x08\x0b-\x1f\ufffe]", " ", text).strip()


def read_pdf(path: Path) -> list[str]:
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(path))
    texts = [clean(page.get_textpage().get_text_bounded()) for page in pdf]
    pdf.close()
    return texts


def main():
    root = dataset_dir(NAME)
    pages = load_jsonl(root / "processed" / "pages.jsonl")
    docs = list(dict.fromkeys(p["doc"] for p in pages))
    with ProcessPoolExecutor(6) as pool:
        texts = pool.map(read_pdf, [root / "raw" / "pdfs" / f"{d}.pdf" for d in docs], chunksize=8)
        text_of = {page_id(d, i): t for d, doc_texts in zip(docs, texts) for i, t in enumerate(doc_texts)}
    rows = [{"page_id": p["page_id"], "text": text_of[p["page_id"]]} for p in pages]
    out = root / "parsed" / PARSER
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "pages.jsonl", rows)
    print(f"{len(rows)} pages, {sum(not r['text'] for r in rows)} empty; wrote {out / 'pages.jsonl'}")


if __name__ == "__main__":
    main()

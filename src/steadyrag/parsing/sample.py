"""The 200 pages used to compare parsers, and the comparison itself.

Pages come only from documents outside the held-out half, so choosing a parser can't
leak into the final scores. The sample leans towards the pages where parsers differ:

  80 pages with no stored text      (40 with a table, 40 without)
  40 pages of text over a page image (20 and 20)
  80 digital pages                   (60 and 20)

Within each group, pages that hold evidence for a tuning question come first, and no
document gives more than 3 pages. Because the mix is not the collection's own, scores are
reported per kind of page, and the overall figure weights each group by its real size.

Usage:
  python -m steadyrag.parsing.sample choose            # writes data/ohr-bench/parse-sample/pages.jsonl
  python -m steadyrag.parsing.sample score             # stored text and every parser's saved output
"""

import argparse
import io
import json
import zlib
from collections import Counter, defaultdict

from steadyrag.datasets import dataset_dir
from steadyrag.datasets.goldset import document, has_cjk
from steadyrag.datasets.ohrbench import NAME, load_jsonl, write_jsonl
from steadyrag.eval.parsing import reference_tables, score_page, words

QUOTAS = {
    ("no-text", True): 40, ("no-text", False): 40,
    ("text-over-image", True): 20, ("text-over-image", False): 20,
    ("digital", True): 60, ("digital", False): 20,
}
PAGES_PER_DOC = 3
MIN_WORDS = 30
SAMPLE_DIR = dataset_dir(NAME) / "parse-sample"
METRICS = ["words found", "words right", "order", "rows kept", "table cells", "evidence"]


def eligible(pages: list[dict], heldout_docs: set[str]) -> dict[tuple, list[dict]]:
    """Usable pages per (kind, has a table) group."""
    groups = defaultdict(list)
    for p in pages:
        if p["doc"] in heldout_docs or not p["reference_ok"] or has_cjk(p["reference"]):
            continue
        group = p["kind"], bool(reference_tables(p["reference"]))
        if group in QUOTAS and len(words(p["reference"])) >= MIN_WORDS:
            groups[group].append(p)
    return groups


def choose(groups: dict[tuple, list[dict]], evidence_pages: set[str]) -> list[dict]:
    """Evidence pages first, then a fixed pseudo-random order; at most PAGES_PER_DOC per document."""
    per_doc, chosen = Counter(), []
    for group, quota in QUOTAS.items():
        ordered = sorted(groups[group], key=lambda p: (p["page_id"] not in evidence_pages, zlib.crc32(p["page_id"].encode())))
        taken = 0
        for p in ordered:
            if taken < quota and per_doc[p["doc"]] < PAGES_PER_DOC:
                per_doc[p["doc"]] += 1
                taken += 1
                chosen.append({"page_id": p["page_id"], "doc": p["doc"], "page": p["page"], "kind": group[0], "table": group[1]})
        if taken < quota:
            raise SystemExit(f"{group}: only {taken} of {quota} pages")
    return chosen


def one_page_pdf(doc: str, page: int) -> bytes:
    """That page alone as a PDF, with its stored text and images untouched."""
    import pypdfium2 as pdfium

    source = pdfium.PdfDocument(str(dataset_dir(NAME) / "raw" / "pdfs" / f"{doc}.pdf"))
    target, out = pdfium.PdfDocument.new(), io.BytesIO()
    target.import_pages(source, [page])
    target.save(out)
    return out.getvalue()


def score(sample: list[dict], outputs: dict[str, dict], references: dict[str, str], evidence: dict[str, list]) -> list[dict]:
    return [
        {"group": (p["kind"], p["table"]),
         **score_page(references[p["page_id"]], outputs[p["page_id"]], evidence.get(p["page_id"], []))}
        for p in sample
    ]


def average(rows: list[dict], metric: str, weights: dict[tuple, int] | None = None) -> float | None:
    """Mean over the pages the metric applies to, each group weighted by its real size if given."""
    by_group = defaultdict(list)
    for r in rows:
        if metric in r:
            by_group[r["group"] if weights else None].append(r[metric])
    if not by_group:
        return None
    weight = {g: weights[g] if weights else 1 for g in by_group}
    return sum(weight[g] * sum(v) / len(v) for g, v in by_group.items()) / sum(weight.values())


def print_table(title: str, scores: dict[str, list[dict]], keep=lambda row: True, weights=None):
    print(title)
    print(f"  {'':14}" + "".join(f"{m:>13}" for m in METRICS))
    for parser, rows in scores.items():
        values = [average([r for r in rows if keep(r)], m, weights) for m in METRICS]
        print(f"  {parser:14}" + "".join(f"{'-' if v is None else format(v, '.3f'):>13}" for v in values))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["choose", "score"])
    step = parser.parse_args().step
    root = dataset_dir(NAME)
    pages = load_jsonl(root / "processed" / "pages.jsonl")
    gold = load_jsonl(root / "goldset" / "gold.jsonl")
    groups = eligible(pages, {document(p) for q in gold if q["split"] == "heldout" for p in q["pages"]})
    tune = [q for q in gold if q["split"] == "tune"]

    if step == "choose":
        sample = choose(groups, {p for q in tune for p in q["pages"]})
        SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
        write_jsonl(SAMPLE_DIR / "pages.jsonl", sample)
        print(f"{len(sample)} pages from {len({p['doc'] for p in sample})} documents; groups available:",
              {g: len(v) for g, v in groups.items()})
        return

    sample = load_jsonl(SAMPLE_DIR / "pages.jsonl")
    references = {p["page_id"]: p["reference"] for p in pages}
    evidence = defaultdict(list)
    for q in tune:
        if len(q["pages"]) == 1:  # a multi-page question's evidence isn't all on one page
            evidence[q["pages"][0]].append(q["evidence"])
    stored = {r["page_id"]: {"text": r["text"]} for r in load_jsonl(root / "parsed" / "stored-text" / "pages.jsonl")}
    outputs = {"stored text": stored}
    for path in sorted(SAMPLE_DIR.glob("*/pages.jsonl")):
        if not path.parent.name.endswith("-trial"):
            outputs[path.parent.name] = {r["page_id"]: r for r in load_jsonl(path)}
    scores = {name: score(sample, out, references, evidence) for name, out in outputs.items()}
    weights = {g: len(groups[g]) for g in QUOTAS}
    print_table("All pages, weighted to the collection's mix", scores, weights=weights)
    for kind in dict.fromkeys(k for k, _ in QUOTAS):
        print_table(f"{kind} ({sum(p['kind'] == kind for p in sample)} pages)", scores, lambda r, k=kind: r["group"][0] == k)
    (SAMPLE_DIR / "scores.json").write_text(json.dumps(
        {name: [{"page_id": p["page_id"], **r} for p, r in zip(sample, rows)] for name, rows in scores.items()}) + "\n")


if __name__ == "__main__":
    main()

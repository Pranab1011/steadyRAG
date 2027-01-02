"""Score what the answering model would read: is the answer's evidence in the first N tokens?

Page scores can't compare chunk sizes alone: five large chunks hold far more text than five
small ones. Here every option gets the same budget. Ranked chunks are added in order, the
last one cut where the budget ends, and a question counts as found when every piece of its
evidence is in that text.

- Only text from the question's own pages counts, in page order.
- Evidence is the dataset's human-checked text, so the match is approximate: EVIDENCE_FOUND
  of its different words, within a stretch of text WINDOW times as long as the evidence.
  Without the stretch, longer texts would match by chance more often.
- Small-to-big: each text chunk is replaced by its whole page, once per page. A picture
  description stays as it is.

Usage: python -m steadyrag.eval.context [--split tune] [--budgets 1000 2000 4000]
"""

import argparse
import json
from collections import Counter, defaultdict

from steadyrag.chunking import fill
from steadyrag.datasets import dataset_dir
from steadyrag.datasets.goldset import EVIDENCE_FOUND
from steadyrag.datasets.ohrbench import NAME, load_jsonl
from steadyrag.eval.pages import rank_pages
from steadyrag.eval.parsing import words

METHOD = "hybrid + rerank"
BUDGET = 2000
WINDOW = 3
MIN_WINDOW = 50  # words
SETS = {
    "256": "stored-docling-fixed256-32-pictures",
    "512": "stored-docling-fixed512-64-pictures",
    "1024": "stored-docling-fixed1024-128-pictures",
}


def small_to_big(ranked: list[str], chunks: dict[str, dict], page_text: dict[str, str]) -> list[dict]:
    pieces, seen = [], set()
    for docid in ranked:
        chunk = chunks[docid]
        if "picture" in chunk:
            pieces.append(chunk)
        elif (page := chunk["pages"][0]) not in seen:
            seen.add(page)
            pieces.append({"docid": f"{page}/0", "pages": [page], "text": page_text[page]})
    return pieces


def _place(piece: dict) -> tuple[bool, int]:
    """Text chunks in page order, then pictures."""
    last = piece["docid"].rsplit("/", 1)[1]
    return last.startswith("picture-"), int(last.removeprefix("picture-"))


def near_together(wanted: list[str], text: list[str]) -> bool:
    """Whether some stretch of `text` holds EVIDENCE_FOUND of the different words in `wanted`."""
    targets = set(wanted)
    size, needed = max(MIN_WINDOW, WINDOW * len(wanted)), EVIDENCE_FOUND * len(targets)
    inside, different = Counter(), 0
    for i, word in enumerate(text):
        if word in targets:
            inside[word] += 1
            different += inside[word] == 1
            if different >= needed:
                return True
        if i >= size - 1 and (old := text[i - size + 1]) in targets:
            inside[old] -= 1
            different -= inside[old] == 0
    return False


def evidence_found(question: dict, pieces: list[dict]) -> bool:
    by_page = defaultdict(list)
    for piece in sorted(pieces, key=_place):
        if piece["pages"][0] in question["pages"]:
            by_page[piece["pages"][0]] += words(piece["text"])
    evidence = [w for e in question["evidence"] if (w := words(e))]
    if not evidence:
        raise ValueError(f"no evidence words for question {question['id']}")
    return all(any(near_together(e, text) for text in by_page.values()) for e in evidence)


def load_options(names: dict[str, str] = SETS) -> tuple[dict[str, dict[str, list[dict]]], list[dict], dict[str, str]]:
    """({option: {question ID: ranked pieces}}, questions, page texts); small-to-big searches the 256 chunks."""
    root = dataset_dir(NAME)
    page_text = {p["page_id"]: p["text"] for p in load_jsonl(root / "parsed" / "stored-docling" / "pages.jsonl")}
    options = {}
    for option, name in names.items():
        chunks = {c["docid"]: c for c in load_jsonl(root / "chunks" / name / "chunks.jsonl")}
        run = json.loads((root / "results" / name / "runs.json").read_text())["runs"][METHOD]
        options[option] = {q: [chunks[d] for d in ranked] for q, ranked in run.items()}
        if option == "256":
            options["small-to-big"] = {q: small_to_big(ranked, chunks, page_text) for q, ranked in run.items()}
    return options, load_jsonl(root / "goldset" / "gold.jsonl"), page_text


def page_hit(question: dict, pieces: list[dict], k: int) -> bool:
    ranked = rank_pages([p["docid"] for p in pieces], {p["docid"]: p["pages"] for p in pieces})
    return bool(set(question["pages"]) & set(ranked[:k]))


def score(options: dict, questions: list[dict], budgets: list[int]) -> dict[str, dict[str, dict[str, bool]]]:
    """{option: {measure: {question ID: found}}}"""
    return {
        option: {
            **{f"page first {k}": {q["id"]: page_hit(q, ranked[q["id"]], k) for q in questions} for k in (1, 5)},
            **{f"evidence {b}": {q["id"]: evidence_found(q, fill(ranked[q["id"]], b)) for q in questions} for b in budgets},
        }
        for option, ranked in options.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["tune", "heldout"], default="tune")
    parser.add_argument("--budgets", type=int, nargs="+", default=[1000, BUDGET, 4000])
    args = parser.parse_args()
    options, questions, _ = load_options()
    questions = [q for q in questions if q["split"] == args.split]
    scores = score(options, questions, args.budgets)
    out = dataset_dir(NAME) / "results" / f"chunking-{args.split}.json"
    out.write_text(json.dumps(scores) + "\n")
    measures = list(next(iter(scores.values())))
    print(f"{args.split}, {len(questions)} questions\n{'':14}" + "".join(f"{m:>15}" for m in measures))
    for option, by_measure in scores.items():
        print(f"{option:14}" + "".join(f"{sum(by_measure[m].values()) / len(questions):>15.3f}" for m in measures))


if __name__ == "__main__":
    main()

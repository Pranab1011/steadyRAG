"""Score parsed pages against OHR-Bench's human-checked page text.

Per page:
- words found:  share of the reference's words that the parser produced (repeats counted);
- words right:  share of the parser's words that are in the reference, charts included;
- order:        how similar the two word sequences are, 0 to 1 (difflib's ratio);
- rows kept:    of each (row label, number) pair in the reference's tables, the share that
                stands on one line of the output. Plain text can score here too;
- table cells:  F1 over neighbouring cells, the ICDAR 2013 table measure: each filled cell
                paired with the next filled cell to its right and below. Needs real tables;
- evidence:     for tuning questions on the page, whether their evidence is readable
                (goldset.EVIDENCE_FOUND of its words are in the output).

Words are compared lowercased, without punctuation, LaTeX commands or thousands commas.
The reference's <chart> blocks don't count against a parser: reading charts is stage 5's
job. They count only where a question's evidence is itself a chart.
"""

import re
import unicodedata
from collections import Counter
from difflib import SequenceMatcher

from steadyrag.datasets.goldset import EVIDENCE_FOUND
from steadyrag.parsing.tables import Table, html_tables, latex_tables


def words(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"\\(begin|end)\{\w+\*?\}(\{[^\n]*?\}(?=\s))?|\\multi(column|row)(\[\w\])?\{\d+\}\{[^{}]*\}", " ", text)
    text = re.sub(r"\\[a-zA-Z]+|</?[a-z]+[^<>]*>", " ", text)
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)
    return re.findall(r"\d+(?:\.\d+)?|[^\W\d_]+", text.lower())


def without_charts(reference: str) -> str:
    return re.sub(r"<chart>.*?</chart>", " ", reference, flags=re.S)


def word_scores(reference: str, output: str) -> dict[str, float]:
    ref, out = words(without_charts(reference)), words(output)
    shared = sum((Counter(ref) & Counter(out)).values())
    right = sum((Counter(words(reference)) & Counter(out)).values())
    return {
        "words found": shared / len(ref) if ref else 0.0,
        "words right": right / len(out) if out else 0.0,
        "order": SequenceMatcher(None, ref, out, autojunk=False).ratio() if out else 0.0,
    }


def reference_tables(reference: str) -> list[Table]:
    text = without_charts(reference)
    return latex_tables(text) + html_tables(text)


def neighbours(tables: list[Table]) -> Counter:
    """(direction, cell, next filled cell) for every filled cell."""
    pairs = Counter()
    for table in tables:
        grid = [[" ".join(words(c)) for c in row] for row in table]
        for i, row in enumerate(grid):
            filled = [c for c in row if c]
            pairs.update(("right", a, b) for a, b in zip(filled, filled[1:]))
            for j, cell in enumerate(row):
                below = next((r[j] for r in grid[i + 1 :] if j < len(r) and r[j]), None)
                if cell and below:
                    pairs["below", cell, below] += 1
    return pairs


def table_f1(reference: list[Table], output: list[Table]) -> float:
    ref, out = neighbours(reference), neighbours(output)
    shared = sum((ref & out).values())
    return 2 * shared / (ref.total() + out.total()) if shared else 0.0


def rows_kept(reference: list[Table], output: str) -> float | None:
    """None if the reference has no row with a worded label and a number."""
    lines = [set(words(line)) for line in output.splitlines()]
    kept = total = 0
    for table in reference:
        for row in table:
            cells = [words(c) for c in row if words(c)]
            if len(cells) < 2 or not any(w.isalpha() for w in cells[0]):
                continue
            label = set(cells[0])
            same_line = [line for line in lines if label <= line]
            for cell in cells[1:]:
                if len(cell) == 1 and cell[0][0].isdigit():
                    total += 1
                    kept += any(cell[0] in line for line in same_line)
    return kept / total if total else None


def evidence_readable(evidence: list[str], output: str) -> bool:
    wanted = set(words(" ".join(evidence)))
    if not wanted:
        raise ValueError(f"evidence without words: {evidence}")
    return len(wanted & set(words(output))) >= EVIDENCE_FOUND * len(wanted)


def score_page(reference: str, parsed: dict, evidence: list[list[str]] = ()) -> dict:
    """Every score that applies to this page."""
    scores = word_scores(reference, parsed["text"])
    if tables := reference_tables(reference):
        scores["table cells"] = table_f1(tables, parsed.get("tables", []))
        if (kept := rows_kept(tables, parsed["text"])) is not None:
            scores["rows kept"] = kept
    if evidence:
        scores["evidence"] = sum(evidence_readable(e, parsed["text"]) for e in evidence) / len(evidence)
    return scores

"""Read relevance labels in the TREC qrels format: query_id  Q0  doc_id  label."""

from collections import defaultdict
from pathlib import Path


def load_qrels(path: str | Path) -> dict[str, dict[str, int]]:
    """Return {query_id: {doc_id: label}}. Every judged passage is kept, relevant or not."""
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 4:
                raise ValueError(f"{path}:{line_no}: expected 4 columns, got {len(parts)}")
            query_id, _, doc_id, label = parts
            qrels[query_id][doc_id] = int(label)
    return dict(qrels)


def relevant_ids(qrels: dict[str, dict[str, int]]) -> dict[str, set[str]]:
    """Return {query_id: set of doc_ids with label > 0}. Queries with none are left out."""
    out = {q: {d for d, label in docs.items() if label > 0} for q, docs in qrels.items()}
    return {q: docs for q, docs in out.items() if docs}

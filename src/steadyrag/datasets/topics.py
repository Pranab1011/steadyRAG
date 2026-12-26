"""Read questions in the TREC topics format: query_id <TAB> question."""

from pathlib import Path


def load_topics(path: str | Path) -> dict[str, str]:
    """Return {query_id: question}, in file order."""
    topics = {}
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 2:
                raise ValueError(f"{path}:{line_no}: expected 2 tab-separated columns, got {len(parts)}")
            query_id, question = parts
            topics[query_id] = question
    return topics

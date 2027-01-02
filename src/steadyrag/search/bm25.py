"""BM25 keyword search with bm25s.

Decisions:
- Indexed text is "title\\ntext", the same text the embedding models read.
- English Snowball stemming ("novels" -> "novel") and bm25s's English stopword list.
  Tokens are runs of 2+ letters or digits, lowercased, so "1813" is kept.
- BM25 settings are bm25s's defaults: k1 = 1.5, b = 0.75, Lucene's scoring variant.
- Passages scoring 0 share no word with the question; bm25s still returns them to fill
  k slots, but they are filler, so they are dropped. A question with no matching word
  gets an empty result rather than arbitrary passages.
"""

import json
from pathlib import Path

import bm25s
import Stemmer

SETTINGS = {"k1": 1.5, "b": 0.75, "method": "lucene", "stemmer": "english", "stopwords": "en"}
_STEMMER = Stemmer.Stemmer(SETTINGS["stemmer"])


def _tokenize(texts: list[str]):
    return bm25s.tokenize(
        texts,
        stopwords=SETTINGS["stopwords"],
        stemmer=_STEMMER,
        return_ids=False,
        show_progress=False,
    )


class BM25Index:
    def __init__(self, retriever: bm25s.BM25, passage_ids: list[str]):
        self.retriever = retriever
        self.passage_ids = passage_ids

    @classmethod
    def build(cls, passages: list[dict]) -> "BM25Index":
        retriever = bm25s.BM25(k1=SETTINGS["k1"], b=SETTINGS["b"], method=SETTINGS["method"])
        retriever.index(_tokenize([f"{p['title']}\n{p['text']}" for p in passages]), show_progress=False)
        return cls(retriever, [p["docid"] for p in passages])

    def save(self, directory: Path, extra_info: dict) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.retriever.save(str(directory / "bm25s"))
        (directory / "passage_ids.txt").write_text("\n".join(self.passage_ids) + "\n")
        (directory / "info.json").write_text(json.dumps({**extra_info, "settings": SETTINGS}, indent=2) + "\n")

    @classmethod
    def load(cls, directory: Path) -> "BM25Index":
        retriever = bm25s.BM25.load(str(directory / "bm25s"))
        return cls(retriever, (directory / "passage_ids.txt").read_text().splitlines())

    def search(self, questions: list[str], k: int = 100) -> list[list[str]]:
        """Top-k passage IDs per question, best first, without zero-score filler."""
        k = min(k, len(self.passage_ids))
        docs, scores = self.retriever.retrieve(_tokenize(questions), k=k, show_progress=False)
        return [
            [self.passage_ids[d] for d, s in zip(row_docs, row_scores) if s > 0]
            for row_docs, row_scores in zip(docs, scores)
        ]


def is_current(directory: Path, passages_sha256: str) -> bool:
    info_path = directory / "info.json"
    if not info_path.exists():
        return False
    info = json.loads(info_path.read_text())
    return info.get("passages_sha256") == passages_sha256 and info.get("settings") == SETTINGS

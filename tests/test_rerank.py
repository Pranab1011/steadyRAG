"""Tests for stage 7 reranking, with a fake cross-encoder in place of the real model."""

import json

import numpy as np
import pytest

from steadyrag.search import rerank


class WordOverlapReranker:
    """Scores a pair by how many question words appear in the passage."""

    def __init__(self):
        self.batches = []

    def predict(self, pairs, batch_size):
        self.batches.append(batch_size)
        return np.array([len(set(q.lower().split()) & set(p.lower().split())) for q, p in pairs], dtype=float)


def test_rerank_one_orders_by_score_and_keeps_first_stage_order_on_ties():
    texts = {"a": "nothing here", "b": "jane austen wrote it", "c": "also nothing", "d": "austen"}
    fake = WordOverlapReranker()
    assert rerank.rerank_one(fake, "did jane austen", ["a", "b", "c", "d"], texts) == ["b", "d", "a", "c"]
    assert fake.batches == [4]  # all of a question's candidates in one batch


def test_passage_text_is_title_then_text():
    assert rerank.passage_text({"title": "Iceland", "text": "An island."}) == "Iceland\nAn island."


PASSAGES = [
    {"docid": "1#0", "title": "Pride and Prejudice", "text": "An 1813 novel by Jane Austen.", "source": "labelled"},
    {"docid": "1#1", "title": "Pride and Prejudice", "text": "A 2005 film by Joe Wright.", "source": "sibling"},
    {"docid": "2#0", "title": "Iceland", "text": "An island country in the North Atlantic.", "source": "labelled"},
    {"docid": "3#0", "title": "Volcano", "text": "A rupture in the crust of a planet.", "source": "random"},
]
TOPICS = {"q1": "novel by Jane Austen", "q2": "island country North Atlantic", "q3": "rupture in the crust"}
QRELS = {"q1": {"1#0": 1, "1#1": 0}, "q2": {"2#0": 1}, "q3": {"3#0": 1}}


@pytest.fixture
def fake_dataset(tmp_path, monkeypatch):
    sub = "tiny"
    (tmp_path / "processed" / sub).mkdir(parents=True)
    with open(tmp_path / "processed" / sub / "passages.jsonl", "w") as f:
        for p in PASSAGES:
            f.write(json.dumps(p) + "\n")
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "qrels.tsv").write_text(
        "".join(f"{q} Q0 {d} {l}\n" for q, docs in QRELS.items() for d, l in docs.items())
    )
    (tmp_path / "raw" / "topics.tsv").write_text("".join(f"{q}\t{t}\n" for q, t in TOPICS.items()))
    # vectors that put every question's relevant passage last, so only reranking can fix it
    d = tmp_path / "embeddings" / sub / "bge-m3"
    d.mkdir(parents=True)
    passages = np.eye(4, 8, dtype=np.float32)
    queries = np.array([[0.1, 0.9, 0.5, 0.4, 0, 0, 0, 0],
                        [0.5, 0.9, 0.1, 0.4, 0, 0, 0, 0],
                        [0.5, 0.9, 0.4, 0.1, 0, 0, 0, 0]], dtype=np.float32)
    np.save(d / "passages.npy", passages)
    np.save(d / "queries.npy", queries)
    (d / "passage_ids.txt").write_text("\n".join(p["docid"] for p in PASSAGES) + "\n")
    (d / "query_ids.txt").write_text("\n".join(TOPICS) + "\n")
    manifest = {"files": {"qrels-dev": {"path": "raw/qrels.tsv"}, "topics-dev": {"path": "raw/topics.tsv"}}}
    monkeypatch.setattr(rerank, "dataset_dir", lambda name: tmp_path)
    monkeypatch.setattr(rerank, "load_manifest", lambda name: manifest)
    monkeypatch.setattr(rerank, "N_TUNE", 2)
    monkeypatch.setattr(rerank, "load_reranker", lambda model, device: WordOverlapReranker())
    monkeypatch.setattr(rerank, "significance", lambda runs, qrels, ids: {})
    return sub, tmp_path


def test_run_rerank_improves_order_keeps_membership_and_saves_runs(fake_dataset):
    sub, base = fake_dataset
    result = rerank.run_rerank("fake", sub, device="cpu")
    assert result["skipped"] is False
    rows = {r["method"]: r for r in result["rows"]}
    assert list(rows) == ["bge-m3", "hybrid rrf (bm25 + bge-m3)", "bge-m3 + rerank", "hybrid rrf (bm25 + bge-m3) + rerank"]
    assert rows["bge-m3"]["tune ndcg@10"] < rows["bge-m3 + rerank"]["tune ndcg@10"] == 1.0
    assert rows["bge-m3"]["tune misses@5"] == 0 and rows["bge-m3"]["p50_ms"] is None
    assert rows["bge-m3 + rerank"]["p50_ms"] is not None
    for method in ["bge-m3", "hybrid rrf (bm25 + bge-m3)"]:
        assert rows[method]["heldout recall@50"] == rows[f"{method} + rerank"]["heldout recall@50"]

    saved = json.loads((base / "results" / sub / "stage7_reranked_runs.json").read_text())
    assert saved["runs"]["bge-m3 + rerank"]["q1"][0] == "1#0"
    assert set(saved["runs"]) == {"bge-m3 + rerank", "hybrid rrf (bm25 + bge-m3) + rerank"}

    assert rerank.run_rerank("fake", sub, device="cpu")["skipped"] is True
    assert rerank.run_rerank("fake", sub, device="cpu", force=True)["skipped"] is False

"""End-to-end test of the stage 4 comparison on a tiny fake dataset."""

import json

import numpy as np
import pytest

from steadyrag.search import compare

PASSAGES = [
    {"docid": "1#0", "title": "Pride and Prejudice", "text": "An 1813 novel by Jane Austen.", "source": "labelled"},
    {"docid": "1#1", "title": "Pride and Prejudice", "text": "A 2005 film by Joe Wright.", "source": "sibling"},
    {"docid": "2#0", "title": "Iceland", "text": "An island country in the North Atlantic.", "source": "labelled"},
    {"docid": "3#0", "title": "Volcano", "text": "A rupture in the crust of a planet.", "source": "random"},
]
TOPICS = {"q1": "Who wrote Pride and Prejudice?", "q2": "Where is Iceland?", "q3": "What is a volcano?"}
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

    # vectors where each question points at its relevant passage
    pids = [p["docid"] for p in PASSAGES]
    passages = np.eye(4, 8, dtype=np.float32)
    queries = passages[[0, 2, 3]]
    for model in ["bge-m3", "e5-large"]:
        d = tmp_path / "embeddings" / sub / model
        d.mkdir(parents=True)
        np.save(d / "passages.npy", passages)
        np.save(d / "queries.npy", queries)
        (d / "passage_ids.txt").write_text("\n".join(pids) + "\n")
        (d / "query_ids.txt").write_text("\n".join(TOPICS) + "\n")

    manifest = {"files": {"qrels-dev": {"path": "raw/qrels.tsv"}, "topics-dev": {"path": "raw/topics.tsv"}}}
    monkeypatch.setattr(compare, "dataset_dir", lambda name: tmp_path)
    monkeypatch.setattr(compare, "load_manifest", lambda name: manifest)
    monkeypatch.setattr(compare, "N_TUNE", 2)
    return sub, tmp_path


def test_compare_scores_every_method_and_saves_results(fake_dataset):
    sub, base = fake_dataset
    result = compare.compare("fake", sub)
    methods = [r["method"] for r in result["rows"]]
    assert methods == ["bm25", "bge-m3", "e5-large", "hybrid rrf (bm25 + bge-m3)"]
    assert result["questions"] == {"tune": 2, "heldout": 1}
    for row in result["rows"]:
        assert {"tune ndcg@10", "heldout ndcg@10", "p50_ms", "p95_ms"} <= set(row)
    vector = next(r for r in result["rows"] if r["method"] == "bge-m3")
    assert vector["tune recall@5"] == 1.0 and vector["heldout recall@5"] == 1.0
    assert (base / "results" / sub / "stage4_search_methods.json").exists()
    assert result["notes"]["bm25_index"].startswith("built")


def test_bm25_index_is_reused_on_a_second_run(fake_dataset):
    sub, _ = fake_dataset
    compare.compare("fake", sub)
    assert compare.compare("fake", sub, force=True)["notes"]["bm25_index"] == "loaded"


def test_a_saved_result_is_reused_until_forced(fake_dataset):
    sub, _ = fake_dataset
    assert compare.compare("fake", sub)["skipped"] is False
    assert compare.compare("fake", sub)["skipped"] is True
    assert compare.compare("fake", sub, force=True)["skipped"] is False


def test_significance_is_reported_against_bge_m3(fake_dataset):
    sub, _ = fake_dataset
    sig = compare.compare("fake", sub)["significance_heldout_ndcg@10_vs_bge-m3"]
    assert set(sig) == {"bm25", "e5-large", "hybrid rrf (bm25 + bge-m3)"}
    for stats in sig.values():
        assert 0 <= stats["p"] <= 1
        assert stats["wins"] + stats["ties"] + stats["losses"] == 1  # one held-out question

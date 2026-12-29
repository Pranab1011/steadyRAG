"""Tests for the stage 13 outage test. The SteadyVec wiring needs steadyvec (Python 3.11+ to install)."""

import json

import numpy as np
import pytest

from steadyrag import outage
from steadyrag.search import bm25

steadyvec = pytest.importorskip("steadyvec")

DIMS = 1024  # SteadyVec checks bge-m3 and e5 vectors against the sizes it knows
PASSAGES = [
    {"docid": "1#0", "title": "Pride and Prejudice", "text": "A novel by Jane Austen.", "source": "labelled"},
    {"docid": "2#0", "title": "Iceland", "text": "An island country in the Atlantic.", "source": "labelled"},
    {"docid": "3#0", "title": "Volcano", "text": "A rupture in the crust.", "source": "labelled"},
    {"docid": "4#0", "title": "Comet", "text": "An icy body in space.", "source": "random"},
]
TOPICS = {"q1": "Who wrote the novel?", "q2": "Which island country?", "q3": "What is a rupture?", "q4": "What icy body?"}
QRELS = {"q1": {"1#0": 1}, "q2": {"2#0": 1}, "q3": {"3#0": 1}, "q4": {"4#0": 1}}


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


@pytest.fixture
def fake_dataset(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    passages = unit(rng.normal(size=(4, DIMS))).astype(np.float32)
    bge_q = unit(passages + 0.3 * unit(rng.normal(size=(4, DIMS)))).astype(np.float32)  # question i near passage i
    rotation, _ = np.linalg.qr(rng.normal(size=(DIMS, DIMS)))
    e5_q = (bge_q @ rotation.T).astype(np.float32)  # another model's space: a rotation of bge-m3's
    sub = "tiny"
    for model, queries, extra in [("bge-m3", bge_q, {}), ("e5-large", e5_q, {"queries_noprefix.npy": e5_q})]:
        d = tmp_path / "embeddings" / sub / model
        d.mkdir(parents=True)
        np.save(d / "passages.npy", passages)
        np.save(d / "queries.npy", queries)
        for name, v in extra.items():
            np.save(d / name, v)
        (d / "passage_ids.txt").write_text("\n".join(p["docid"] for p in PASSAGES) + "\n")
        (d / "query_ids.txt").write_text("\n".join(TOPICS) + "\n")
        (d / "info.json").write_text(json.dumps({"passages_sha256": "sha"}))
    bm25.BM25Index.build(PASSAGES).save(tmp_path / "indexes" / sub / "bm25", {"passages_sha256": "sha"})
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "qrels.tsv").write_text("".join(f"{q} Q0 {d} {l}\n" for q, ds in QRELS.items() for d, l in ds.items()))
    (tmp_path / "raw" / "topics.tsv").write_text("".join(f"{q}\t{t}\n" for q, t in TOPICS.items()))
    manifest = {"files": {"qrels-dev": {"path": "raw/qrels.tsv"}, "topics-dev": {"path": "raw/topics.tsv"}}}
    monkeypatch.setattr(outage, "dataset_dir", lambda name: tmp_path)
    monkeypatch.setattr(outage, "load_manifest", lambda name: manifest)
    monkeypatch.setattr(outage, "split_questions", lambda ids, n: ([], list(ids)))
    monkeypatch.setattr(outage, "significance", lambda runs, qrels, ids, baseline: {})
    translator = steadyvec.translation_model("multilingual-e5-large", "bge-m3")(lambda v: v @ rotation)
    return sub, translator


def test_the_embedder_switches_to_the_translated_backup_when_bge_m3_is_down():
    vec = unit(np.ones((1, DIMS), dtype=np.float32))[0]
    translator = steadyvec.translation_model("multilingual-e5-large", "bge-m3")(lambda v: -v)
    embed, state = outage.outage_embedder({"q": vec}, {"q": vec}, translator)
    normal = embed(["q"])
    assert normal.model == "bge-m3" and normal.translated is False
    state["down"] = True
    during = embed(["q"])
    assert during.model == "multilingual-e5-large" and during.translated is True
    assert np.allclose(during[0], -vec, atol=1e-5)


def test_run_outage_scores_every_row_and_translation_recovers_the_space(fake_dataset):
    sub, translator = fake_dataset
    result = outage.run_outage("fake", sub, translator=translator)
    rows = {r["method"]: r for r in result["rows"]}
    assert list(rows) == [outage.ROWS[k] for k in ["normal", "translated", "translated_prefix", "raw", "raw_prefix"]] + [
        outage.BM25, outage.ROWS["hybrid_normal"], outage.ROWS["hybrid_translated"]]
    normal, translated = rows[outage.ROWS["normal"]], rows[outage.ROWS["translated"]]
    assert normal["heldout ndcg@10"] == translated["heldout ndcg@10"] == 1.0
    assert result["cosine_with_real_bge_m3"][outage.ROWS["translated"]] == pytest.approx(1.0, abs=1e-3)
    assert abs(result["cosine_with_real_bge_m3"][outage.ROWS["raw"]]) < 0.2
    assert result["answered_by"][outage.ROWS["translated"]] == [["multilingual-e5-large", True]]
    assert outage.run_outage("fake", sub, translator=translator)["skipped"] is True

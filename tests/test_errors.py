"""Tests for the stage 6 error analysis."""

import json

import numpy as np
import pytest

from steadyrag.eval import errors

# question q1: relevant 1#0 (article 1); 1#1 judged not relevant; 2#0 judged not relevant
QRELS = {"q1": {"1#0": 1, "1#1": 0, "2#0": 0}, "q2": {"5#0": 1, "5#1": 1}}


def test_tags_combine_label_and_article():
    judged, answer_articles = QRELS["q1"], {"1"}
    assert errors.tag("1#0", judged, answer_articles) == "relevant"
    assert errors.tag("1#1", judged, answer_articles) == "judged not relevant, answer article"
    assert errors.tag("2#0", judged, answer_articles) == "judged not relevant, other article"
    assert errors.tag("1#7", judged, answer_articles) == "unjudged, answer article"
    assert errors.tag("9#3", judged, answer_articles) == "unjudged, other article"


def test_rank_buckets_and_signal_priority():
    assert errors.first_relevant_rank(["a", "b", "c"], {"c"}) == 3
    assert errors.first_relevant_rank(["a"], {"c"}) is None
    assert [errors.rank_bucket(r) for r in [3, 6, 15, 50, 100, None]] == [
        "1-5", "6-10", "11-20", "21-50", "51-100", "not in top 100",
    ]
    both = ["judged not relevant, answer article", "unjudged, answer article"]
    assert errors.signal(both) == "unjudged, answer article"
    assert errors.signal(["judged not relevant, answer article"]) == "judged not relevant, answer article"
    assert errors.signal(["unjudged, other article"]) == "other articles only"


def test_analyse_counts_misses_partial_hits_and_bm25_wins():
    vector_run = {
        "q1": ["1#7", "1#1", "2#0", "9#0", "9#1", "9#2", "1#0"],  # miss; relevant at rank 7
        "q2": ["5#0", "9#0", "9#1", "9#2", "9#3"],  # hit, but only 1 of 2 relevant
    }
    bm25_run = {"q1": ["1#0"], "q2": ["9#9"]}
    result = errors.analyse(vector_run, bm25_run, QRELS, ["q1", "q2"])
    assert result["questions"] == 2 and result["misses"] == 1
    assert result["hits_missing_some_relevant"] == 1
    assert result["bm25_hits_where_vector_misses"] == 1
    assert result["vector_hits_where_bm25_misses"] == 1
    miss = result["miss_details"][0]
    assert miss["signal"] == "unjudged, answer article"
    assert miss["first_relevant_rank"] == 7 and miss["bm25_first_relevant_rank"] == 1
    assert result["misses_by_first_relevant_rank"]["6-10"] == 1
    assert result["misses_within_rerank_depth_50"] == 1
    assert result["top_tag_share"]["relevant"] == 0.1  # 1 of the 10 passages shown
    assert sum(result["top_tag_share"].values()) == pytest.approx(1.0)


def test_review_file_shows_question_relevant_and_tagged_top():
    vector_run = {"q1": ["1#7", "1#1", "2#0", "9#0", "9#1"]}
    miss = errors.analyse(vector_run, {}, QRELS, ["q1"])["miss_details"]
    passages = {"1#0": {"title": "Pride and Prejudice", "text": "An 1813 novel by Jane Austen."},
                "1#7": {"title": "Pride and Prejudice", "text": "word " * 200}}
    text = errors.misses_markdown(miss, {"q1": "Who wrote Pride and Prejudice?"}, passages, chars=50)
    assert "## 1. q1: Who wrote Pride and Prejudice?" in text
    assert "`1#0` **Pride and Prejudice**: An 1813 novel by Jane Austen." in text
    assert "1. [unjudged, answer article] `1#7`" in text
    assert "`9#0` (not in the subset)" in text
    assert "bge-m3 rank > 100, BM25 rank > 100" in text
    long_line = next(line for line in text.splitlines() if "`1#7`" in line)
    assert long_line.endswith(" …") and len(long_line) < 120  # cut at a word, near 50 chars


PASSAGES = [
    {"docid": "1#0", "title": "Pride and Prejudice", "text": "An 1813 novel by Jane Austen.", "source": "labelled"},
    {"docid": "1#1", "title": "Pride and Prejudice", "text": "A 2005 film by Joe Wright.", "source": "sibling"},
    {"docid": "2#0", "title": "Iceland", "text": "An island country in the North Atlantic.", "source": "labelled"},
    {"docid": "3#0", "title": "Volcano", "text": "A rupture in the crust of a planet.", "source": "random"},
]
TOPICS = {"q1": "Who wrote Pride and Prejudice?", "q2": "Where is Iceland?", "q3": "What is a volcano?"}


@pytest.fixture
def fake_dataset(tmp_path, monkeypatch):
    sub = "tiny"
    (tmp_path / "processed" / sub).mkdir(parents=True)
    with open(tmp_path / "processed" / sub / "passages.jsonl", "w") as f:
        for p in PASSAGES:
            f.write(json.dumps(p) + "\n")
    qrels = {q: {"1#0": 1} for q in TOPICS}  # every answer is the novel passage
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "qrels.tsv").write_text(
        "".join(f"{q} Q0 {d} {l}\n" for q, docs in qrels.items() for d, l in docs.items())
    )
    (tmp_path / "raw" / "topics.tsv").write_text("".join(f"{q}\t{t}\n" for q, t in TOPICS.items()))
    # every question points at the film passage 1#1: unjudged, from the answer's article
    d = tmp_path / "embeddings" / sub / "bge-m3"
    d.mkdir(parents=True)
    np.save(d / "passages.npy", np.eye(4, 8, dtype=np.float32))
    np.save(d / "queries.npy", np.eye(4, 8, dtype=np.float32)[[1, 1, 1]])
    (d / "passage_ids.txt").write_text("\n".join(p["docid"] for p in PASSAGES) + "\n")
    (d / "query_ids.txt").write_text("\n".join(TOPICS) + "\n")
    manifest = {"files": {"qrels-dev": {"path": "raw/qrels.tsv"}, "topics-dev": {"path": "raw/topics.tsv"}}}
    monkeypatch.setattr(errors, "dataset_dir", lambda name: tmp_path)
    monkeypatch.setattr(errors, "load_manifest", lambda name: manifest)
    monkeypatch.setattr(errors, "N_TUNE", 2)
    monkeypatch.setattr(errors, "K", 1)
    return sub, tmp_path


def test_run_analysis_writes_both_outputs_and_reuses_them(fake_dataset):
    sub, base = fake_dataset
    result = errors.run_analysis("fake", sub)
    assert result["skipped"] is False
    assert result["questions"] == 2 and result["misses"] == 2
    assert result["misses_by_signal"]["unjudged, answer article"] == 2
    review = (base / "results" / sub / "stage6_misses.md").read_text()
    assert "## 2. " in review and "[unjudged, answer article] `1#1`" in review
    assert (base / "indexes" / sub / "bm25").exists()
    assert errors.run_analysis("fake", sub)["skipped"] is True
    assert errors.run_analysis("fake", sub, force=True)["skipped"] is False

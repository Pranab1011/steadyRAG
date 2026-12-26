"""Tests for the embedding step, using a fake encoder so no model is downloaded."""

import hashlib
import json
from dataclasses import asdict, replace

import numpy as np
import pytest

from steadyrag.datasets.topics import load_topics
from steadyrag.embed import MODELS, embed_subset, is_current, passage_text, query_text

BGE, E5 = MODELS["bge-m3"], MODELS["e5-large"]
PASSAGES = [
    {"docid": "1#0", "title": "Pride and Prejudice", "text": "An 1813 novel by Jane Austen."},
    {"docid": "1#1", "title": "Pride and Prejudice", "text": "It follows Elizabeth Bennet."},
    {"docid": "2#0", "title": "Iceland", "text": "An island country."},
]
TOPICS = {"q1": "Who wrote Pride and Prejudice?", "q2": "Where is Iceland?"}


class FakeEncoder:
    """Turns each text into a fixed pseudo-random unit vector, and records what it saw."""

    def __init__(self, dims: int = 8):
        self.dims = dims
        self.seen: list[str] = []

    def encode(self, texts, batch_size, normalize_embeddings, convert_to_numpy, show_progress_bar):
        assert normalize_embeddings
        self.seen.extend(texts)
        rows = []
        for t in texts:
            seed = int(hashlib.sha256(t.encode()).hexdigest()[:8], 16)
            v = np.random.default_rng(seed).standard_normal(self.dims)
            rows.append(v / np.linalg.norm(v))
        return np.array(rows, dtype=np.float16)


def test_passage_text_has_title_then_text_and_model_prefix():
    assert passage_text(PASSAGES[0], BGE) == "Pride and Prejudice\nAn 1813 novel by Jane Austen."
    assert passage_text(PASSAGES[0], E5) == "passage: Pride and Prejudice\nAn 1813 novel by Jane Austen."


def test_query_text_prefix_only_where_the_model_needs_it():
    assert query_text("Where is Iceland?", BGE) == "Where is Iceland?"
    assert query_text("Where is Iceland?", E5) == "query: Where is Iceland?"
    assert query_text("Where is Iceland?", E5, prefix=False) == "Where is Iceland?"


def test_files_line_up_ids_with_vectors(tmp_path):
    stats = embed_subset(FakeEncoder(), BGE, PASSAGES, TOPICS, tmp_path, batch_size=2)
    vectors = np.load(tmp_path / "passages.npy")
    ids = (tmp_path / "passage_ids.txt").read_text().split()
    assert ids == ["1#0", "1#1", "2#0"]
    assert vectors.shape == (3, 8) and vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-3)
    assert (tmp_path / "query_ids.txt").read_text().split() == ["q1", "q2"]
    assert np.load(tmp_path / "queries.npy").shape == (2, 8)
    assert stats["passages"] == 3 and stats["queries"] == 2 and stats["dimensions"] == 8


def test_plain_queries_are_saved_only_for_models_with_a_query_prefix(tmp_path):
    embed_subset(FakeEncoder(), BGE, PASSAGES, TOPICS, tmp_path / "bge", batch_size=2)
    encoder = FakeEncoder()
    embed_subset(encoder, E5, PASSAGES, TOPICS, tmp_path / "e5", batch_size=2)
    assert not (tmp_path / "bge" / "queries_noprefix.npy").exists()
    assert (tmp_path / "e5" / "queries_noprefix.npy").exists()
    assert "query: Where is Iceland?" in encoder.seen and "Where is Iceland?" in encoder.seen


def test_load_topics_reads_tab_separated_questions(tmp_path):
    path = tmp_path / "topics.tsv"
    path.write_text("0\tIs Creole a pidgin of French?\n20\tWhat percentage of the air is oxygen?\n")
    assert load_topics(path) == {"0": "Is Creole a pidgin of French?", "20": "What percentage of the air is oxygen?"}


def test_load_topics_rejects_a_bad_line(tmp_path):
    path = tmp_path / "topics.tsv"
    path.write_text("0\tfine\nbroken line\n")
    with pytest.raises(ValueError, match="2 tab-separated"):
        load_topics(path)


def test_model_settings_match_their_published_configs():
    # Checked against each model's sentence-transformers config at the pinned revision.
    assert (BGE.pooling, BGE.query_prefix, BGE.passage_prefix) == ("cls", "", "")
    assert (E5.pooling, E5.query_prefix, E5.passage_prefix) == ("mean", "query: ", "passage: ")
    assert all(len(m.revision) == 40 for m in MODELS.values())
    assert {k: m.max_tokens for k, m in MODELS.items()} == {"bge-m3": 512, "e5-large": 512}


def _finish(out_dir, model, sha="abc"):
    embed_subset(FakeEncoder(), model, PASSAGES, TOPICS, out_dir, batch_size=2)
    (out_dir / "info.json").write_text(json.dumps({"passages_sha256": sha, "model": asdict(model)}))


def test_is_current_for_a_finished_matching_run(tmp_path):
    _finish(tmp_path, E5)
    assert is_current(tmp_path, "abc", E5)


def test_is_current_false_when_subset_or_model_changed(tmp_path):
    _finish(tmp_path, BGE)
    assert not is_current(tmp_path, "different-subset", BGE)
    assert not is_current(tmp_path, "abc", replace(BGE, max_tokens=256))


def test_is_current_false_without_info_or_a_file(tmp_path):
    embed_subset(FakeEncoder(), E5, PASSAGES, TOPICS, tmp_path, batch_size=2)
    assert not is_current(tmp_path, "abc", E5)  # no info.json: the run never finished
    _finish(tmp_path, E5)
    (tmp_path / "queries_noprefix.npy").unlink()
    assert not is_current(tmp_path, "abc", E5)

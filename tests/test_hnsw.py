"""Tests for the stage 5 sweep, using Qdrant's in-process local mode.

Local mode searches exactly and ignores HNSW settings, so these tests check the plumbing
(ID mapping, overlap, choosing ef, output shape), not HNSW behaviour itself.
"""

import numpy as np
import pytest
from qdrant_client import QdrantClient

from steadyrag.search import hnsw
from steadyrag.search.exact import exact_search


def unit(a):
    return (a / np.linalg.norm(a, axis=1, keepdims=True)).astype(np.float32)


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    passages = unit(rng.standard_normal((300, 16)))
    queries = unit(passages[:20] + 0.1 * rng.standard_normal((20, 16)))
    passage_ids = [f"{i}#0" for i in range(300)]
    query_ids = [f"q{i}" for i in range(20)]
    qrels = {f"q{i}": {f"{i}#0": 1} for i in range(20)}
    return passages, queries, passage_ids, query_ids, qrels


def test_overlap():
    assert hnsw.overlap([1, 2, 3], [1, 2, 4, 5]) == 0.5
    assert hnsw.overlap([], []) == 1.0


def test_search_returns_row_ids_matching_numpy_exact_search(data):
    passages, queries, passage_ids, query_ids, _ = data
    client = QdrantClient(":memory:")
    hnsw.build_collection(client, "c", passages, {"m": 16}, wait_for_index=False)
    expected = exact_search(queries[:1], passages, ["q"], passage_ids, k=10)["q"]
    got = [passage_ids[i] for i in hnsw.search(client, "c", queries[0], 10, exact=True)]
    assert got == expected


def test_sweep_rows_and_chosen_ef(data, monkeypatch):
    passages, queries, passage_ids, query_ids, qrels = data
    monkeypatch.setattr(hnsw, "N_TUNE", 10)
    result = hnsw.sweep(
        QdrantClient(":memory:"), passages, queries, passage_ids, query_ids, qrels,
        configs=[{"m": 8}, {"m": 16, "quantization": "int8"}], ef_values=[10, 32], wait_for_index=False,
    )
    rows = result["rows"]
    assert [(r["config"], r["ef"]) for r in rows] == [
        ("exact", None), ("bge_m3_m8", 10), ("bge_m3_m8", 32),
        ("bge_m3_m16_quantizationint8", 10), ("bge_m3_m16_quantizationint8", 32),
    ]
    # local mode is exact, so every setting matches exact search and the smallest ef wins
    assert all(r["overlap@10"] == 1.0 for r in rows)
    assert result["chosen_ef"] == {"bge_m3_m8": 10, "bge_m3_m16_quantizationint8": 10}
    assert result["questions"] == {"tune": 10, "heldout": 10}
    assert rows[0]["heldout ndcg@10"] == rows[1]["heldout ndcg@10"]


def test_float16_config_sets_the_collection_datatype(data):
    passages = data[0]
    client = QdrantClient(":memory:")
    hnsw.build_collection(client, "half", passages, {"m": 16, "datatype": "float16"}, wait_for_index=False)
    hnsw.build_collection(client, "full", passages, {"m": 16}, wait_for_index=False)
    assert client.get_collection("half").config.params.vectors.datatype == hnsw.models.Datatype.FLOAT16
    assert client.get_collection("full").config.params.vectors.datatype is None


def test_disk_size_waits_for_the_folder_to_settle_and_splits_out_the_wal(tmp_path, monkeypatch):
    shard = tmp_path / "collections" / "c" / "0"
    (shard / "wal").mkdir(parents=True)
    (shard / "segments").mkdir()
    (shard / "temp_segments").mkdir()
    (shard / "wal" / "open-1").write_bytes(b"x" * 1_000_000)
    (shard / "segments" / "vectors").write_bytes(b"x" * 3_000_000)
    old_copy = shard / "temp_segments" / "building"
    old_copy.write_bytes(b"x" * 3_000_000)
    calls = []

    def fake_sleep(_):
        calls.append(1)
        if len(calls) == 2:  # the optimiser finishes and removes its working copy
            old_copy.unlink()

    monkeypatch.setattr(hnsw.time, "sleep", fake_sleep)
    assert hnsw.collection_disk_mb(tmp_path, "c") == (4.0, 1.0)
    assert hnsw.collection_disk_mb(None, "c") == (None, None)

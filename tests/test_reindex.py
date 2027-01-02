"""Tests for stage 12 re-indexing on an in-memory Qdrant."""

import numpy as np
import pytest
from qdrant_client import QdrantClient, models

from steadyrag.search import reindex

DOCIDS = [f"{n}#0" for n in range(25)]


def vectors(seed=0):
    v = np.random.default_rng(seed).normal(size=(len(DOCIDS), 8)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_point_ids_and_names_are_deterministic():
    assert reindex.point_id("12#3") == reindex.point_id("12#3") != reindex.point_id("12#4")
    assert reindex.collection_name("abc") == reindex.collection_name("abc") != reindex.collection_name("abd")
    assert reindex.collection_name("abc", "b").endswith("_b")


def test_rerun_upserts_without_duplicates_and_keeps_the_alias():
    client = QdrantClient(":memory:")
    first = reindex.reindex(client, vectors(), DOCIDS, "sha", wait=False)
    assert first["created"] is True and first["check"]["ok"] and first["previous"] is None
    second = reindex.reindex(client, vectors(), DOCIDS, "sha", wait=False)
    assert second["created"] is False and second["collection"] == first["collection"]
    assert second["check"] == first["check"] and second["check"]["duplicates"] == 0
    assert client.count(reindex.ALIAS, exact=True).count == len(DOCIDS)
    assert reindex.alias_target(client) == first["collection"]


def test_a_new_tag_swaps_the_alias_and_drops_all_but_the_previous():
    client = QdrantClient(":memory:")
    a = reindex.reindex(client, vectors(), DOCIDS, "sha", wait=False)["collection"]
    b = reindex.reindex(client, vectors(), DOCIDS, "sha", tag="b", wait=False)
    assert b["previous"] == a and reindex.alias_target(client) == b["collection"] and b["dropped"] == []
    c = reindex.reindex(client, vectors(), DOCIDS, "sha", tag="c", wait=False)
    assert c["dropped"] == [a]
    names = {x.name for x in client.get_collections().collections}
    assert names == {b["collection"], c["collection"]}
    hit = client.query_points(reindex.ALIAS, query=vectors()[3].tolist(), limit=1).points[0]
    assert hit.payload["docid"] == DOCIDS[3]


def test_a_failed_check_leaves_the_alias_where_it_was():
    client = QdrantClient(":memory:")
    good = reindex.reindex(client, vectors(), DOCIDS, "sha", wait=False)["collection"]
    bad = reindex.collection_name("sha", "bad")
    reindex.ensure_collection(client, bad, 8)
    client.upsert(bad, models.Batch(ids=[reindex.point_id("stray#0")], vectors=[vectors()[0].tolist()],
                                    payloads=[{"docid": "stray#0"}]))
    with pytest.raises(RuntimeError, match="failed its check"):
        reindex.reindex(client, vectors(), DOCIDS, "sha", tag="bad", wait=False)
    assert reindex.alias_target(client) == good
    with pytest.raises(ValueError):
        reindex.reindex(client, vectors()[:3], DOCIDS, "sha", wait=False)


def test_another_corpus_never_touches_the_live_collections():
    client = QdrantClient(":memory:")
    live = [reindex.reindex(client, vectors(), DOCIDS, "sha", tag=t, wait=False)["collection"] for t in ("", "b")]
    docs = [reindex.reindex(client, vectors(), DOCIDS, sha, alias="documents", wait=False) for sha in ("x", "y", "z")]
    assert all(d["collection"].startswith("documents_") for d in docs)
    assert docs[2]["dropped"] == [docs[0]["collection"]]
    assert reindex.alias_target(client) == live[1] and client.collection_exists(live[0])
    reindex.reindex(client, vectors(), DOCIDS, "sha", tag="c", wait=False)
    assert client.collection_exists(docs[1]["collection"]) and client.collection_exists(docs[2]["collection"])


def test_a_collection_another_alias_uses_is_kept():
    client = QdrantClient(":memory:")
    first = reindex.reindex(client, vectors(), DOCIDS, "sha", wait=False)["collection"]
    reindex.swap_alias(client, first, "pinned")
    for tag in ("b", "c"):
        assert reindex.reindex(client, vectors(), DOCIDS, "sha", tag=tag, wait=False)["dropped"] == []

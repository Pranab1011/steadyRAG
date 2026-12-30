"""Tests for the stage 9 service, with fake models and a fake Claude over an in-memory Qdrant."""

import json

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from fakes import FakeClaude, HashEncoder, OverlapReranker
from steadyrag.search import bm25, reindex
from steadyrag.service import keys as keyfile
from steadyrag.service.app import Components, create_app
from steadyrag.service.cache import Cache
from steadyrag.service.config import Settings, parse_faults
from steadyrag.service.reliability import Faults
from steadyrag.service.retrieval import Retriever
from steadyrag.service.traces import JsonlTraces, PostgresTraces, read_jsonl

PASSAGES = [
    {"docid": "1#0", "title": "Pride and Prejudice", "text": "Pride and Prejudice is a novel by Jane Austen published in 1813."},
    {"docid": "1#1", "title": "Pride and Prejudice", "text": "The 2005 film was directed by Joe Wright."},
    {"docid": "2#0", "title": "Jane Austen", "text": "Jane Austen was born in Steventon in 1775."},
    {"docid": "3#0", "title": "Iceland", "text": "Iceland is an island country in the North Atlantic."},
    {"docid": "4#0", "title": "Volcano", "text": "A volcano is a rupture in the crust of a planet."},
    {"docid": "5#0", "title": "Comet", "text": "A comet is an icy small body in space."},
]


def build_retriever(faults=None, cache=True, backup=False):
    encoder = HashEncoder()
    vectors = encoder.encode([f"{p['title']}\n{p['text']}" for p in PASSAGES])
    qdrant = QdrantClient(":memory:")
    reindex.reindex(qdrant, vectors, [p["docid"] for p in PASSAGES], "sha", wait=False)
    return Retriever(encoder=encoder, reranker=OverlapReranker(), bm25_index=bm25.BM25Index.build(PASSAGES),
                     passages={p["docid"]: p for p in PASSAGES}, qdrant=qdrant, collection="passages", k=2,
                     first_stage_depth=6, rerank_depth=4, embedding_cache=Cache(100, 3600) if cache else None,
                     faults=faults or Faults({}), qdrant_retries=3,
                     **(backup_models() if backup else {}))


def backup_models():
    """A stand-in backup model and translator: the same hashing, so translated vectors still find passages."""
    from steadyvec import translation_model

    translated = []

    @translation_model("fake-e5", "fake-bge")
    def translator(vectors):
        translated.append(len(vectors))
        return vectors

    translator.calls = translated
    return {"backup_encoder": HashEncoder(), "translator": translator, "embed_retry_after_s": 3600}


@pytest.fixture
def service(tmp_path):
    users = keyfile.create(3, tmp_path)
    claude = FakeClaude()
    settings = Settings(rate_limit_per_min=5, history_turns=2, admin_key="admin")
    components = Components(retriever=build_retriever(), llm=claude, keys=keyfile.load_keys(tmp_path / "keys.json"),
                            traces=JsonlTraces(tmp_path / "traces.jsonl"), embedding_cache=None,
                            answer_cache=Cache(100, 3600))
    components.embedding_cache = components.retriever.embedding_cache
    with TestClient(create_app(settings, components)) as client:
        yield client, users, claude, tmp_path


def auth(user):
    return {"Authorization": f"Bearer {user['key']}"}


def chat(client, user, message, session="s1", use_cache=True):
    body = {"session_id": session, "user_id": user["user_id"], "message": message, "use_cache": use_cache}
    events, event = [], None
    with client.stream("POST", "/chat", json=body, headers=auth(user)) as response:
        assert response.status_code == 200, response.read()
        for line in response.iter_lines():
            if line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: "):
                events.append((event, json.loads(line[6:])))
    return events


def test_retriever_fuses_reranks_and_times_every_step():
    found = build_retriever().retrieve("Who wrote the novel Pride and Prejudice?")
    assert [p["docid"] for p in found.passages][0] == "1#0" and len(found.passages) == 2
    assert set(found.timings_ms) == {"embed", "search", "bm25", "fuse", "rerank"}
    assert found.index_version.startswith("passages_") and found.cache["embedding"] == "miss"


def test_retriever_retries_qdrant_faults_and_counts_them():
    retriever = build_retriever(faults=Faults({"qdrant": 0.5}, seed=1))
    results = [retriever.retrieve(q, use_cache=False) for q in ["novel Austen", "island country", "icy comet"] * 3]
    assert all(r.passages for r in results)
    assert sum(r.retries.get("qdrant", 0) for r in results) > 0


def test_health_search_and_auth(service):
    client, users, _, _ = service
    health = client.get("/health").json()
    assert health["status"] == "ok" and health["passages"] == len(PASSAGES)
    body = {"user_id": users[0]["user_id"], "query": "island country"}
    assert client.post("/search", json=body).status_code == 401
    assert client.post("/search", json=body, headers=auth(users[1])).status_code == 403
    found = client.post("/search", json=body, headers=auth(users[0])).json()
    assert found["passages"][0]["docid"] == "3#0" and "rerank" in found["timings_ms"]


def test_chat_streams_a_cited_answer_and_writes_a_trace(service):
    client, users, claude, tmp = service
    events = chat(client, users[0], "Who wrote the novel Pride and Prejudice?")
    kinds = [e for e, _ in events]
    assert kinds[0] == "meta" and kinds[-1] == "done" and "token" in kinds and "citation" in kinds
    done = events[-1][1]
    assert done["refused"] is False and done["citations"] == ["1#0"] and done["cost_usd"] > 0
    assert claude.streams[0]["messages"][0]["content"][0]["type"] == "search_result"
    trace = read_jsonl(tmp / "traces.jsonl")[-1]
    assert trace["endpoint"] == "chat" and trace["status"] == "ok" and trace["passage_ids"][0] == "1#0"
    assert {"embed", "search", "bm25", "fuse", "rerank", "llm_first_token", "total"} <= set(trace["timings_ms"])
    assert trace["tokens"]["input"] == 1000 and trace["cache"] == {"answer": "miss", "embedding": "miss"}


def test_chat_refuses_when_the_passages_do_not_answer(service):
    client, users, _, _ = service
    done = chat(client, users[0], "zzz qqq xxx")[-1][1]
    assert done["refused"] is True and done["citations"] == [] and not done["answer"].startswith("NO ANSWER")


def test_follow_up_is_rewritten_with_history(service):
    client, users, claude, tmp = service
    chat(client, users[0], "Who wrote Pride and Prejudice?", session="a")
    done = chat(client, users[0], "When was she born?", session="a")[-1][1]
    assert done["question"] == "Who wrote Pride and Prejudice? When was she born?"
    assert "rewrite" in done["timings_ms"] and len(claude.creates) == 1
    chat(client, users[0], "When was she born?", session="b")  # a new session has no history
    assert len(claude.creates) == 1
    assert read_jsonl(tmp / "traces.jsonl")[1]["rewritten"] is True


def test_answer_cache_hits_on_the_normalised_question_and_can_be_bypassed(service):
    client, users, claude, _ = service
    chat(client, users[0], "Who wrote Pride and Prejudice?", session="x")
    hit = chat(client, users[0], "who wrote   pride and prejudice", session="y")
    assert hit[0][1]["cached"] is True and hit[-1][1]["cached"] is True and len(claude.streams) == 1
    chat(client, users[0], "Who wrote Pride and Prejudice?", session="z", use_cache=False)
    assert len(claude.streams) == 2
    assert client.post("/admin/cache/clear", headers={"X-Admin-Key": "wrong"}).status_code == 404
    assert client.post("/admin/cache/clear", headers={"X-Admin-Key": "admin"}).json() == {"cleared": True}
    chat(client, users[0], "Who wrote Pride and Prejudice?", session="w")
    assert len(claude.streams) == 3


def test_rate_limit_per_user(service):
    client, users, _, _ = service
    body = {"user_id": users[2]["user_id"], "query": "comet"}
    codes = [client.post("/search", json=body, headers=auth(users[2])).status_code for _ in range(7)]
    assert codes[:5] == [200] * 5 and codes[5:] == [429, 429]
    other = {"user_id": users[1]["user_id"], "query": "comet"}
    assert client.post("/search", json=other, headers=auth(users[1])).status_code == 200


def test_llm_retries_before_the_first_token_but_not_after(service):
    client, users, claude, tmp = service
    claude.fail = 1
    done = chat(client, users[0], "island country Iceland", session="r")[-1]
    assert done[0] == "done" and read_jsonl(tmp / "traces.jsonl")[-1]["retries"] == {"llm": 1}
    claude.fail_after = 1  # breaks after a token has been sent: no retry, an error event
    events = chat(client, users[0], "novel Austen Pride", session="r2", use_cache=False)
    assert events[-1][0] == "error" and read_jsonl(tmp / "traces.jsonl")[-1]["status"] == "error"


def test_keys_are_stored_hashed_and_kept_on_rerun(tmp_path):
    users = keyfile.create(2, tmp_path)
    stored = keyfile.load_keys(tmp_path / "keys.json")
    assert users[0]["key"] not in json.dumps(stored)
    assert keyfile.user_for(users[1]["key"], stored) == "user02" and keyfile.user_for("srk_nope", stored) is None
    assert keyfile.create(2, tmp_path) == users and keyfile.create(2, tmp_path, force=True) != users


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("STEADYRAG_QDRANT_URL", "http://q:6333")
    monkeypatch.setenv("STEADYRAG_CACHE", "0")
    monkeypatch.setenv("STEADYRAG_FAULTS", "qdrant:0.3, llm:0.1")
    s = Settings.from_env()
    assert s.qdrant_url == "http://q:6333" and s.cache is False and s.model == "claude-haiku-5-5"
    assert s.faults == {"qdrant": 0.3, "llm": 0.1} and parse_faults("") == {}


def test_postgres_traces_create_the_table_and_insert(tmp_path):
    executed = []

    class Connection:
        def execute(self, sql, params=None):
            executed.append((sql, params))

    sink = PostgresTraces("postgresql://x", connect=lambda url, autocommit: Connection())
    sink.write({"request_id": "r1", "ts": "2026-12-29T00:00:00+00:00", "user_id": "u", "endpoint": "chat",
                "status": "ok", "timings_ms": {"total": 12.5}, "cost_usd": 0.001})
    assert "create table if not exists request_traces" in executed[0][0]
    assert executed[1][1][:7] == ("r1", "2026-12-29T00:00:00+00:00", "u", "chat", "ok", 12.5, 0.001)


def test_bge_m3_outage_switches_to_the_translated_backup_and_keeps_its_vectors_out_of_the_cache():
    faults = Faults({"embed": 1.0})
    retriever = build_retriever(faults=faults, backup=True)
    found = retriever.retrieve("Who wrote Pride and Prejudice?")
    assert found.embedded_by == "e5-large -> bge-m3"
    assert found.cache["embedding"] == "not stored"
    assert found.passages[0]["docid"] == "1#0"
    assert retriever.on_backup()
    assert retriever.embedder.backup.translate.calls == [1]
    assert retriever.embedding_cache.stats()["entries"] == 0


def test_bge_m3_vectors_are_cached_and_used_during_an_outage():
    faults = Faults({})
    retriever = build_retriever(faults=faults, backup=True)
    assert retriever.retrieve("Who wrote Pride and Prejudice?").embedded_by == "bge-m3"
    faults.rates["embed"] = 1.0
    again = retriever.retrieve("Who wrote Pride and Prejudice?")
    assert (again.cache["embedding"], again.embedded_by) == ("hit", "bge-m3")
    assert not retriever.on_backup()


def test_without_a_backup_a_bge_m3_outage_fails_the_search():
    retriever = build_retriever(faults=Faults({"embed": 1.0}))
    with pytest.raises(ConnectionError):
        retriever.retrieve("Who wrote Pride and Prejudice?")


def test_search_reports_which_model_embedded_the_question(service):
    client, users, _, tmp_path = service
    reply = client.post("/search", json={"user_id": users[0]["user_id"], "query": "Who wrote Pride and Prejudice?"},
                        headers=auth(users[0])).json()
    assert reply["embedded_by"] == "bge-m3"
    assert client.get("/health").json()["embedding"] == {"main": "bge-m3", "backup": None, "on_backup": False}
    assert read_jsonl(tmp_path / "traces.jsonl")[-1]["embedded_by"] == "bge-m3"

"""The load tester and the stage 11 bench against a real uvicorn server running the fake service."""

import socket
import threading
import time

import pytest
import uvicorn

from fakes import FakeClaude
from steadyrag import loadtest
from steadyrag.service import bench
from steadyrag.service import keys as keyfile
from steadyrag.service.app import Components, create_app
from steadyrag.service.cache import Cache
from steadyrag.service.config import Settings
from steadyrag.service.traces import JsonlTraces
from test_service import build_retriever

QUESTIONS = [f"question {n} about the novel by Jane Austen" for n in range(40)] + ["island country"] * 5


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def server(tmp_path):
    users = keyfile.create(4, tmp_path)
    components = Components(retriever=build_retriever(), llm=FakeClaude(), keys=keyfile.load_keys(tmp_path / "keys.json"),
                            traces=JsonlTraces(tmp_path / "traces.jsonl"), answer_cache=Cache(100, 3600))
    components.embedding_cache = components.retriever.embedding_cache
    port = free_port()
    app = create_app(Settings(rate_limit_per_min=20, admin_key="admin"), components)
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    while not srv.started:
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}", users
    srv.should_exit = True
    thread.join(timeout=10)


def test_load_levels_report_latency_ttft_errors_and_throughput(server):
    base_url, users = server
    rows, replies = loadtest.run(base_url, users, QUESTIONS, levels=[1, 3], requests_per_user=2)
    assert [r["users"] for r in rows] == [1, 3] and [r["requests"] for r in rows] == [2, 6]
    assert all(r["errors"] == 0 and r["throughput_rps"] > 0 for r in rows)
    assert rows[1]["latency_s"]["p99"] >= rows[1]["latency_s"]["p50"] > 0 and rows[1]["ttft_s"]["p50"] is not None
    assert "rerank" in rows[1]["server_ms"] and rows[1]["cached"] == 0
    assert len({r["message"] for r in replies}) == 8  # every request its own question
    with pytest.raises(ValueError, match="users file"):
        loadtest.run(base_url, users, QUESTIONS, levels=[5])


def test_load_counts_refused_keys_as_errors(server):
    base_url, users = server
    stranger = [{"user_id": "nobody", "key": "srk_wrong"}]
    rows, _ = loadtest.run(base_url, stranger, QUESTIONS, levels=[1], requests_per_user=2)
    assert rows[0]["error_rate"] == 1.0 and rows[0]["error_kinds"] == {"HTTP 401": 2}


def test_bench_cache_hits_every_repeat_and_only_repeats(server, monkeypatch):
    base_url, users = server
    monkeypatch.setattr(bench, "heldout_questions", lambda dataset: QUESTIONS[:10])
    monkeypatch.setattr(bench, "N_REQUESTS", 30)
    result = bench.bench_cache(base_url, users, "fake", "admin")
    assert result["cache_off"]["answer_hits"] == 0 and result["cache_off"]["errors"] == 0
    distinct = result["workload"]["distinct_questions"]
    assert result["cache_on"]["answer_hits"] == 30 - distinct and result["cache_on"]["errors"] == 0


def test_bench_ratelimit_refuses_the_rest_of_a_burst(server, monkeypatch):
    base_url, users = server
    monkeypatch.setattr(bench, "BURST", 24)
    assert bench.bench_ratelimit(base_url, users)["status_codes"] == {"200": 20, "429": 4}


def test_zipf_workload_repeats_popular_questions_and_retypes_some():
    work = bench.zipf_workload([f"Q{n}?" for n in range(20)], 200)
    assert len(work) == 200 and work.count("Q0?") > work.count("Q19?")
    assert any(q == "q0" for q in work)


def test_proxy_headers_are_sent_only_when_both_parts_are_set(monkeypatch):
    from steadyrag.service.client import proxy_headers

    monkeypatch.delenv("MODAL_PROXY_KEY", raising=False)
    monkeypatch.delenv("MODAL_PROXY_SECRET", raising=False)
    assert proxy_headers() == {}
    monkeypatch.setenv("MODAL_PROXY_KEY", "wk-1")
    assert proxy_headers() == {}
    monkeypatch.setenv("MODAL_PROXY_SECRET", "ws-2")
    assert proxy_headers() == {"Modal-Key": "wk-1", "Modal-Secret": "ws-2"}

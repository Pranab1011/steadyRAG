"""Tests for serving phase 1's documents, with fake models and a fake Claude."""

import json

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from fakes import HashEncoder, OverlapReranker, message
from steadyrag import chunking
from steadyrag.datasets.ohrbench import write_jsonl
from steadyrag.search import bm25, reindex
from steadyrag.service import app as app_module
from steadyrag.service import build_documents, documents, keys as keyfile
from steadyrag.service.app import Components, create_app
from steadyrag.service.cache import Cache
from steadyrag.service.config import Settings
from steadyrag.service.retrieval import Retriever
from steadyrag.service.traces import JsonlTraces

PICTURE = "law/act 1/0-picture-0.png"
CHUNKS = [
    {"docid": "finance/acme report.pdf#1/0", "pages": ["finance/acme report.pdf#1"], "text": "Acme net sales were 320 million dollars in 2021"},
    {"docid": "finance/acme report.pdf#2/0", "pages": ["finance/acme report.pdf#2"], "text": "Acme opened two factories in Ohio"},
    {"docid": "law/act 1#0/picture-0", "pages": ["law/act 1#0"], "text": "A chart of permits granted per year", "picture": PICTURE},
]
USAGE = {"input_tokens": 1000, "output_tokens": 100}


class FakeClaude:
    """Gives the replies in order; each is a JSON reply, a stop reason or an exception."""

    def __init__(self, *replies):
        self.replies, self.requests = list(replies), []
        self.beta = self.messages = self

    async def create(self, **request):
        self.requests.append(request)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return message("", reply, **USAGE) if isinstance(reply, str) else message(json.dumps(reply), **USAGE)


def reply(short="320 million dollars", citations=(1,), refused=False):
    return {"refused": refused, "short_answer": short, "answer": f"It is {short} [1].", "citations": list(citations)}


@pytest.fixture
def base(tmp_path):
    root = tmp_path / "ohr-bench"
    documents.chunks_file(root, "small").parent.mkdir(parents=True)
    write_jsonl(documents.chunks_file(root, "small"), CHUNKS)
    (documents.pictures_dir(root) / PICTURE).parent.mkdir(parents=True)
    (documents.pictures_dir(root) / PICTURE).write_bytes(b"png")
    return root


@pytest.fixture
def ask(base, tmp_path, monkeypatch):
    """ask(question, *replies) -> (events, the fake Claude)"""
    monkeypatch.setattr(chunking, "_cached_count", lambda text: len(text.split()))
    monkeypatch.setattr(chunking, "cut_to", lambda text, n: " ".join(text.split()[:n]))
    monkeypatch.setattr(app_module, "dataset_dir", lambda name: base)
    chunks = documents.load_chunks(base, "small")
    encoder, qdrant = HashEncoder(), QdrantClient(":memory:")
    texts = {d: c["text"] for d, c in chunks.items()}
    reindex.reindex(qdrant, encoder.encode(list(texts.values())), list(texts), "sha", alias="documents", wait=False)
    retriever = Retriever(encoder=encoder, reranker=OverlapReranker(), passages=chunks, texts=texts, qdrant=qdrant,
                          bm25_index=bm25.BM25Index.build([{**c, "title": ""} for c in CHUNKS]),
                          collection="documents", budget_tokens=12)
    user = keyfile.create(1, tmp_path)[0]
    claude = FakeClaude()
    components = Components(retriever=retriever, llm=claude, keys=keyfile.load_keys(tmp_path / "keys.json"),
                            traces=JsonlTraces(tmp_path / "traces.jsonl"), answer_cache=Cache(10, 60))
    headers = {"Authorization": f"Bearer {user['key']}"}
    with TestClient(create_app(Settings(kind="documents"), components)) as client:

        def run(question, *replies):
            claude.replies = list(replies)
            body = {"session_id": "s", "user_id": user["user_id"], "message": question}
            lines = client.post("/chat", json=body, headers=headers).text.splitlines()
            return [(e[7:], json.loads(d[6:])) for e, d in zip(lines[::3], lines[1::3])], claude

        run.search = lambda query, k: client.post(
            "/search", json={"user_id": user["user_id"], "query": query, "k": k}, headers=headers).json()["passages"]
        yield run


def test_sources_fill_the_budget_and_name_their_page(ask):
    events, claude = ask("Acme net sales 2021?", reply())
    sources = events[0][1]["passages"]
    assert sources[0] == {"rank": 1, "docid": CHUNKS[0]["docid"], "title": "file finance/acme report.pdf, page 2"}
    blocks = claude.requests[0]["messages"][0]["content"]
    assert len(sources) == 2 and blocks[1]["text"].endswith("\nAcme opened two")  # 9 + 3 words
    assert blocks[0]["text"].startswith("[1] (file finance/acme report.pdf, page 2)")


def test_answer_cites_chunks_and_is_cached(ask):
    events, claude = ask("Acme net sales 2021?", reply(citations=[1, 1, 9]))
    assert [e for e, _ in events] == ["meta", "token", "citation", "done"]
    done = events[-1][1]
    assert done["citations"] == [CHUNKS[0]["docid"]] and done["short_answer"] == "320 million dollars"
    assert done["tokens"]["input"] == 1000 and done["cost_usd"] > 0


def test_picture_is_sent_after_its_description_and_a_missing_one_is_skipped(ask, base):
    _, claude = ask("chart permits granted per year", reply())
    assert [b["type"] for b in claude.requests[0]["messages"][0]["content"]][:2] == ["text", "image"]
    (documents.pictures_dir(base) / PICTURE).unlink()
    events, claude = ask("chart of the permits granted per year", reply("x"), reply("x"))
    assert events[-1][0] == "done"
    assert all(b["type"] == "text" for b in claude.requests[-1]["messages"][0]["content"])


def test_refusals_retries_and_failures(ask):
    events, _ = ask("Who runs Acme?", reply("", [], refused=True))
    assert events[-1][1]["refused"] is True and events[-1][1]["citations"] == []
    events, claude = ask("Acme factories Ohio?", ConnectionError("down"), "schema_enforcement_failed", reply())
    done = events[-1][1]
    assert done["retries"] == {"llm": 1} and done["tokens"]["input"] == 2000  # both replies were paid for
    assert ask("Acme sales dollars?", "max_tokens")[0][-1][0] == "error"


def test_search_returns_pages_and_pictures(ask):
    found = ask.search("permits granted per year", 1)
    assert found == [{"rank": 1, **CHUNKS[2], "title": "file law/act 1, page 1"}]


def test_settings_for_documents(monkeypatch):
    monkeypatch.setenv("STEADYRAG_KIND", "documents")
    settings = Settings.from_env()
    assert (settings.dataset, settings.collection) == ("ohr-bench", "documents")
    assert settings.subset == documents.CHUNKS
    monkeypatch.setenv("STEADYRAG_KIND", "pdfs")
    with pytest.raises(ValueError):
        Settings.from_env()
    assert "Wikipedia" not in documents.REWRITE_SYSTEM


def test_build_lists_every_served_file_and_spots_a_damaged_one(base):
    crops = base / "parsed" / "stored-docling" / "crops.jsonl"
    crops.parent.mkdir(parents=True)
    write_jsonl(crops, [{"page_id": "law/act 1#0", "file": PICTURE, "box": [0, 0, 1, 1]}])
    manifest = build_documents.build(base, "small")
    assert f"pictures/served/{PICTURE}" in manifest and "chunks/small/chunks.jsonl" in manifest
    assert build_documents.changed(base, manifest) == []
    index = bm25.BM25Index.load(base / "indexes" / "small" / "bm25")
    assert index.passage_ids == [c["docid"] for c in CHUNKS]  # IDs hold spaces
    (documents.pictures_dir(base) / PICTURE).write_bytes(b"half")
    assert build_documents.changed(base, manifest) == [f"pictures/served/{PICTURE}"]

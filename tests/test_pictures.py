"""Tests for describing pictures; no API calls."""

import json
from types import SimpleNamespace

import steadyrag.pictures as pictures

CROPS = [{"file": "d/0-picture-0.png", "page_id": "d#0"}, {"file": "d/1-picture-0.png", "page_id": "d#1"}]
REPLY = {"type": "chart", "useful": True, "description": "Sales by year."}


class FakeClient:
    def __init__(self, stops):
        self.stops, self.requests = list(stops), []
        self.messages = self

    def create(self, **request):
        self.requests.append(request)
        return SimpleNamespace(stop_reason=self.stops.pop(0), usage=SimpleNamespace(input_tokens=1000, output_tokens=100),
                               content=[SimpleNamespace(type="text", text=json.dumps(REPLY))])


def test_sends_picture_and_shortened_page_text():
    client = FakeClient(["end_turn"])
    record = pictures.describe_one(client, CROPS[0], b"png", "x" * 9000)
    image, text = client.requests[0]["messages"][0]["content"]
    assert image["type"] == "image" and len(text["text"]) < pictures.PAGE_TEXT + 50
    assert record["description"] == "Sales by year." and record["cost_usd"] > 0


def test_refusal_is_an_error_and_schema_failure_is_retried_once():
    assert "error" in pictures.describe_one(FakeClient(["refusal"]), CROPS[0], b"", "")
    client = FakeClient(["schema_enforcement_failed", "end_turn"])
    record = pictures.describe_one(client, CROPS[0], b"", "")
    assert "error" not in record and len(client.requests) == 2


def test_rerun_only_asks_for_missing_pictures(tmp_path, monkeypatch):
    monkeypatch.setattr(pictures, "cut_all", lambda crops: [b"png"] * len(crops))
    log, texts = tmp_path / "log.jsonl", {"d#0": "a", "d#1": "b"}
    pictures.describe(CROPS[:1], texts, log, client=FakeClient(["end_turn"]))
    client = FakeClient(["end_turn"])
    records = pictures.describe(CROPS, texts, log, client=client)
    assert len(client.requests) == 1 and {r["id"] for r in records} == {c["file"] for c in CROPS}


def test_only_useful_descriptions_become_chunks():
    from steadyrag.chunking import picture_chunks

    described = {"d/0-picture-0.png": REPLY, "d/1-picture-0.png": {**REPLY, "useful": False, "description": ""}}
    assert picture_chunks(CROPS, described) == [
        {"docid": "d#0/picture-0", "pages": ["d#0"], "text": "Sales by year.", "picture": "d/0-picture-0.png"}
    ]

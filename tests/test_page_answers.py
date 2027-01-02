"""Tests for answering from page chunks; no API calls."""

import json
from types import SimpleNamespace

import steadyrag.page_answers as answers

Q = {"id": "q1", "question": "Net sales?", "pages": ["d#1"]}
TEXT = {"docid": "d#1/0", "pages": ["d#1"], "text": "Net sales were 320."}
CHART = {"docid": "d#1/picture-0", "pages": ["d#1"], "text": "A chart.", "picture": "d/1-picture-0.png"}


class FakeClient:
    def __init__(self, citations, stop="end_turn"):
        self.reply = {"refused": False, "short_answer": "320", "answer": "320 [1]", "citations": citations}
        self.stop, self.requests, self.messages = stop, [], self

    def create(self, **request):
        self.requests.append(request)
        return SimpleNamespace(stop_reason=self.stop, usage=SimpleNamespace(input_tokens=1000, output_tokens=100),
                               content=[SimpleNamespace(type="text", text=json.dumps(self.reply))])


def test_picture_follows_its_description_and_the_question_is_last():
    blocks = answers.content("Net sales?", [CHART, TEXT], {CHART["picture"]: b"png"})
    assert [b["type"] for b in blocks] == ["text", "image", "text", "text"]
    assert "file d, page 2" in blocks[0]["text"] and blocks[-1]["text"].endswith("Net sales?")
    assert all(b["type"] == "text" for b in answers.content("Net sales?", [CHART, TEXT], {}))


def test_pictures_are_capped():
    many = [{**CHART, "picture": str(n)} for n in range(answers.MAX_PICTURES + 3)]
    blocks = answers.content("?", many, {s["picture"]: b"png" for s in many})
    assert sum(b["type"] == "image" for b in blocks) == answers.MAX_PICTURES


def test_citations_become_pages_and_bad_numbers_are_counted():
    record = answers.answer_one(FakeClient([1, 2, 7]), Q, [TEXT, CHART], {})
    assert record["cited_pages"] == ["d#1"] and record["invalid_citations"] == 1
    assert "error" in answers.answer_one(FakeClient([], stop="refusal"), Q, [TEXT], {})


def test_removed_evidence_never_holds_the_own_document():
    questions = [{"id": str(n), "pages": [f"d{n}#0"]} for n in range(4)]
    sources = {str(n): [{"pages": [f"d{n}#0"]}, {"pages": ["d0#5"]}] for n in range(4)}
    chosen, swapped = answers.swap_evidence(sources, questions, 2)
    assert [q["id"] for q in chosen] == ["0", "1"]
    assert swapped["0"] == [{"pages": ["d2#0"]}]
    assert swapped["1"] == [{"pages": ["d3#0"]}, {"pages": ["d0#5"]}]


def test_rerun_only_asks_what_is_missing(tmp_path):
    log, sources = tmp_path / "log.jsonl", {"q1": [TEXT]}
    first = answers.run("text", [Q], sources, log, client=FakeClient([1]))
    client = FakeClient([1])
    assert answers.run("text", [Q], sources, log, client=client) == first and not client.requests

"""Tests for context lines; no API calls."""

import json
from types import SimpleNamespace

import pytest

from steadyrag.contextual import BEFORE, add_lines, build_jobs, write_all, write_lines

PAGES = [{"page_id": f"d#{n}", "text": f"page {n} " + "x" * 3000} for n in (0, 1, 2, 10)]
CHUNKS = [
    {"docid": "d#10/0", "pages": ["d#10"], "text": "first"},
    {"docid": "d#10/1", "pages": ["d#10"], "text": "second"},
    {"docid": "d#0/0", "pages": ["d#0"], "text": "title"},
]


class FakeClient:
    def __init__(self, *replies):
        self.replies, self.requests, self.messages = list(replies), [], self

    def create(self, **request):
        self.requests.append(request)
        text = json.dumps({"lines": [{"chunk": n, "context": c} for n, c in self.replies.pop(0)]})
        return SimpleNamespace(stop_reason="end_turn", usage=SimpleNamespace(input_tokens=1000, output_tokens=50),
                               content=[SimpleNamespace(type="text", text=text)])


def test_a_page_is_one_job_with_the_page_before_it():
    jobs = {j["id"]: j for j in build_jobs(CHUNKS, PAGES)}
    assert jobs["d#10"]["docids"] == ["d#10/0", "d#10/1"]
    message = jobs["d#10"]["message"]
    assert message.index("page 0") < message.index("<page_before>") < message.index("first") < message.index("second")
    assert "x" * BEFORE in message  # page 2 comes before page 10, by number and not by spelling
    assert "page 0" not in jobs["d#0"]["message"]


def test_every_chunk_needs_a_line():
    job = build_jobs(CHUNKS, PAGES)[0]
    assert "error" in write_lines(FakeClient([(1, "A report")]), job)
    good = write_lines(FakeClient([(2, "B"), (1, "A\n report")]), job)
    assert good["lines"] == {"d#10/0": "A report", "d#10/1": "B"}


def test_failed_pages_are_asked_once_more_and_done_pages_never_again(tmp_path):
    jobs, log = build_jobs(CHUNKS[:2], PAGES), tmp_path / "log.jsonl"
    client = FakeClient([(1, "A")], [(1, "A"), (2, "B")])
    records = write_all(jobs, log, client=client)
    assert len(client.requests) == 2 and len(records) == 1
    assert write_all(jobs, log, client=FakeClient()) == records


def test_the_line_goes_in_front_and_stays_separate():
    records = [{"lines": {"d#10/0": "A report"}}]
    assert add_lines(CHUNKS[:1], records) == [{**CHUNKS[0], "text": "A report\n\nfirst", "context": "A report"}]
    with pytest.raises(ValueError):
        add_lines(CHUNKS, records)

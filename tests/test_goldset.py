"""Tests for choosing the 500 gold questions. No network: Claude is a stand-in."""

import json
from types import SimpleNamespace

import pytest

from steadyrag.datasets.goldset import check, document, drop_reason, select, take

REFERENCES = {
    "d#0": "Revenue grew in Asia. <chart>Asia 40 Europe 25</chart> Staff numbers: Kenya 12 Peru 30",
    "d#1": "Second page, about Norway 77",
}


def question(id_="q", type_="text", pages=("d#0",), evidence="Revenue grew Asia", text="What grew?"):
    return {"id": id_, "type": type_, "pages": list(pages), "evidence": [evidence], "question": text,
            "answer": "a", "domain": "finance"}


@pytest.mark.parametrize(
    "q, reason",
    [
        (question(), None),
        (question(text="哪些县"), "not English"),
        (question(evidence="Something absent entirely"), "evidence not found on its page"),
        (question(evidence="Norway 77"), "evidence not found on its page"),
        (question(pages=("d#0", "d#1"), evidence="Asia 40 Norway 77"), None),
        (question(type_="chart", evidence="Europe 25"), None),
        (question(type_="chart", evidence="Kenya 12"), "chart question answered outside the chart"),
    ],
)
def test_drop_reason(q, reason):
    assert drop_reason(q, REFERENCES) == reason


def test_take_limits_pages_and_documents_whatever_the_input_order():
    qs = [question(f"{d}{p}{i}", pages=(f"{d}#{p}",)) for d in "ab" for p in range(3) for i in range(4)]
    chosen = take(qs, 99, per_page=2, per_doc=5)
    assert len(chosen) == 10
    assert chosen == take(qs[::-1], 99, per_page=2, per_doc=5)


def test_near_duplicates_are_skipped_only_on_the_same_page():
    first = question("a", text="What was the total return for Verizon in 2021?")
    reworded = question("b", text="What was the total return for Verizon in 2021 then?")
    elsewhere = {**reworded, "id": "c", "pages": ["d#1"]}
    assert len(take([first, reworded, elsewhere], 9, 5, 5)) == 3
    assert [q["id"] for q in take([reworded, elsewhere], 9, 5, 5, chosen=[first])] == ["c"]


def test_halves_share_no_document_and_meet_the_quotas():
    qs = [question(f"{t}{d}", t, pages=(f"doc{d}#0",)) for t in ("chart", "text") for d in range(40)]
    gold = select(qs, {"chart": 8, "text": 12})
    halves = [[q for q in gold if q["split"] == s] for s in ("tune", "heldout")]
    assert [len(h) for h in halves] == [20, 20]
    tune_docs, heldout_docs = ({document(q["pages"][0]) for q in h} for h in halves)
    assert not tune_docs & heldout_docs


def test_too_few_questions_raises():
    qs = [question(f"q{d}", pages=(f"doc{d}#0",)) for d in range(10)]
    with pytest.raises(ValueError, match="need 9"):
        select(qs, {"text": 9})


class FakeClaude:
    def __init__(self, stop_reasons):
        self.stop_reasons = list(stop_reasons)
        self.messages = self

    def create(self, **request):
        block = SimpleNamespace(type="text", text=json.dumps({"identifies": "x", "verdict": "clear"}))
        return SimpleNamespace(stop_reason=self.stop_reasons.pop(0), content=[block],
                               usage=SimpleNamespace(input_tokens=100, output_tokens=10))


def test_check_retries_a_bad_schema_reply_and_asks_nothing_twice(tmp_path):
    log = tmp_path / "checks.jsonl"
    client = FakeClaude(["schema_enforcement_failed", "end_turn"])
    records = check([question()], log, client=client)
    assert records[0]["verdict"] == "clear" and records[0]["cost_usd"] == pytest.approx(0.00003)
    assert check([question()], log, client=FakeClaude([])) == records


def test_an_error_is_asked_again_on_the_next_run(tmp_path):
    log = tmp_path / "checks.jsonl"
    assert "error" in check([question()], log, client=FakeClaude(["max_tokens"]))[0]
    assert check([question()], log, client=FakeClaude(["end_turn"]))[0]["verdict"] == "clear"

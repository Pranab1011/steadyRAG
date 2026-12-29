"""Tests for the stage 10 judge, with a fake Claude client."""

import csv
import json
from types import SimpleNamespace

import pytest

from steadyrag.eval import judge

PASSAGES = [
    {"docid": "1#0", "title": "Pride and Prejudice", "text": "A novel by Jane Austen.", "source": "labelled"},
    {"docid": "2#0", "title": "Iceland", "text": "An island country.", "source": "labelled"},
    {"docid": "3#0", "title": "Volcano", "text": "A rupture in the crust.", "source": "labelled"},
    {"docid": "4#0", "title": "Comet", "text": "An icy body.", "source": "random"},
]
TOPICS = {"q1": "Who wrote it?", "q2": "Which island?", "q3": "What is a rupture?", "q4": "What icy body?"}
QRELS = {"q1": {"1#0": 1}, "q2": {"2#0": 1}, "q3": {"3#0": 1}, "q4": {"4#0": 1}}


def answer(condition, q, pids, refused, text="It says so [1].", citations=(1,)):
    return {"config": "c", "condition": condition, "question_id": q, "question": TOPICS[q], "passage_ids": pids,
            "refused": refused, "answer": text, "citations": [] if refused else list(citations), "model": "m",
            "cost_usd": 0.01}


ANSWERS = [
    answer("retrieved", "q1", ["1#0", "4#0"], False),
    answer("retrieved", "q2", ["2#0", "4#0"], True, "Not in the passages."),
    answer("retrieved", "q3", ["4#0", "1#0"], False),  # answered with no relevant passage given
    answer("retrieved", "q4", ["4#0", "1#0"], True, "Missing."),  # held-out refusal with evidence
    answer("evidence removed", "q3", ["1#0", "2#0"], True, "Missing."),
]


class FakeJudge:
    """Supports a claim when the answered passage [1] is relevant to the question."""

    def __init__(self):
        self.requests = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.requests.append(kwargs)
        content = kwargs["messages"][0]["content"]
        refused = "\nRefusal: " in content
        supported = not content.startswith("Question: What is a rupture?")
        data = {"answerable": not content.startswith("Question: Which island?"),
                "claims": [] if refused else [{"claim": "x", "supported": supported, "cited_support": supported}]}
        return SimpleNamespace(stop_reason="end_turn", model="claude-haiku-5-5",
                               content=[SimpleNamespace(type="text", text=json.dumps(data))],
                               usage=SimpleNamespace(input_tokens=1500, output_tokens=200))


@pytest.fixture
def fake_dataset(tmp_path, monkeypatch):
    sub = "tiny"
    (tmp_path / "processed" / sub).mkdir(parents=True)
    (tmp_path / "processed" / sub / "passages.jsonl").write_text("".join(json.dumps(p) + "\n" for p in PASSAGES))
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "qrels.tsv").write_text("".join(f"{q} Q0 {d} {l}\n" for q, ds in QRELS.items() for d, l in ds.items()))
    (tmp_path / "raw" / "topics.tsv").write_text("".join(f"{q}\t{t}\n" for q, t in TOPICS.items()))
    out = tmp_path / "results" / sub
    out.mkdir(parents=True)
    (out / "stage8_answers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ANSWERS))
    manifest = {"files": {"qrels-dev": {"path": "raw/qrels.tsv"}, "topics-dev": {"path": "raw/topics.tsv"}}}
    monkeypatch.setattr(judge, "dataset_dir", lambda name: tmp_path)
    monkeypatch.setattr(judge, "load_manifest", lambda name: manifest)
    monkeypatch.setattr(judge, "N_TUNE", 2)
    monkeypatch.setattr(judge, "split_questions", lambda ids, n: (["q1", "q2"], ["q3", "q4"]))
    return sub, out


def test_judge_message_numbers_passages_and_states_the_reply():
    msg = judge.judge_message(ANSWERS[0], PASSAGES[:2])
    assert msg.startswith("Question: Who wrote it?") and "[2] Iceland\nAn island country." in msg
    assert msg.endswith("Answer: It says so [1].\nCited passages: 1")
    assert judge.judge_message(ANSWERS[1], PASSAGES[:1]).endswith("Refusal: Not in the passages.")
    req = judge.request(ANSWERS[0], PASSAGES[:1])
    assert req["model"] == "claude-haiku-5-5" and req["output_config"]["format"]["schema"] == judge.SCHEMA


def test_verdict_from_claims():
    assert judge.verdict([]) == {"faithful": None, "citations_correct": None, "unsupported_claims": 0}
    v = judge.verdict([{"supported": True, "cited_support": False}, {"supported": True, "cited_support": True}])
    assert v == {"faithful": True, "citations_correct": False, "unsupported_claims": 0}


def test_run_judge_summarises_exports_labels_resumes_and_measures_agreement(fake_dataset, tmp_path):
    sub, out = fake_dataset
    client = FakeJudge()
    labels = tmp_path / "labels.csv"
    result = judge.run_judge("fake", sub, client=client, labels_path=labels)
    assert len(client.requests) == 5 and result["complete"] is True and result["agreement"] is None
    rows = {(r["condition"], r["split"]): r for r in result["rows"]}
    tune = rows[("retrieved", "tune")]
    assert tune["faithful"] == 1.0 and tune["refusals"] == 1 and tune["refusals judged answerable"] == 0.0
    held = rows[("retrieved", "heldout")]
    assert held["answers with no relevant passage in the top 5"] == 1 and held["of those, faithful"] == 0.0
    assert held["refusals judged answerable"] == 1.0
    assert result["label_set"] == {"refused, relevant passage in top 5": 1, "answered, no relevant passage in top 5": 1}

    with open(out / "stage10_hand_labels.csv") as f:
        exported = list(csv.DictReader(f))
    assert [r["key"] for r in exported] == ["retrieved|q4", "retrieved|q3"]
    assert "**[1] Comet** (4#0): An icy body." in (out / "stage10_hand_labels.md").read_text()

    exported[0].update(human_answerable="y")
    exported[1].update(human_answerable="y", human_faithful="y", human_citations_correct="n")
    with open(labels, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(exported[0]))
        writer.writeheader()
        writer.writerows(exported)
    again = FakeJudge()
    result = judge.run_judge("fake", sub, client=again, labels_path=labels)
    assert again.requests == []  # every reply already judged
    assert result["agreement"]["answerable"] == {"labelled": 2, "agreement": 1.0, "kappa": None, "human yes": 2,
                                                  "judge yes": 2, "disagreements": []}
    assert result["agreement"]["faithful"]["agreement"] == 0.0
    assert result["agreement"]["faithful"]["disagreements"] == ["retrieved|q3"]


def test_run_judge_stops_at_the_budget(fake_dataset):
    sub, _ = fake_dataset
    client = FakeJudge()
    result = judge.run_judge("fake", sub, client=client, max_usd=0.0)
    assert client.requests == [] and result["complete"] is False

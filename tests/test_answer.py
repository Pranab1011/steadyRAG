"""Tests for stage 8 answers, with a fake Claude client."""

import json
from types import SimpleNamespace

import pytest

from steadyrag import answer


def reply(data, stop_reason="end_turn", model=answer.MODEL):
    text = data if isinstance(data, str) else json.dumps(data)
    return SimpleNamespace(
        stop_reason=stop_reason,
        model=model,
        content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)],
        usage=SimpleNamespace(input_tokens=1000, output_tokens=200),
    )


class FakeClient:
    """Answers from passage [1] when it shares a word with the question, otherwise refuses."""

    def __init__(self, replies=None):
        self.requests = []
        self.replies = list(replies or [])
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.requests.append(kwargs)
        if self.replies:
            return self.replies.pop(0)
        content = kwargs["messages"][0]["content"]
        passages, question = content.split("\n\nQuestion: ")
        first = passages.split("\n\n")[1].lower()
        if set(question.lower().rstrip("?").split()) & set(first.split()):
            return reply({"refused": False, "answer": "From the passage [1].", "citations": [1]})
        return reply({"refused": True, "answer": "The passages do not say.", "citations": []})


def test_request_puts_passages_first_question_last_and_enforces_the_schema():
    passages = [{"title": "Pride and Prejudice", "text": "By Jane Austen."}]
    req = answer.request("Who wrote it?", passages)
    content = req["messages"][0]["content"]
    assert content.startswith("Passages:\n\n[1] Pride and Prejudice\nBy Jane Austen.")
    assert content.endswith("Question: Who wrote it?")
    assert req["model"] == "claude-haiku-5-5" and "fallbacks" not in req
    assert req["output_config"]["format"]["schema"] == answer.SCHEMA
    opus = answer.request("Who wrote it?", passages, model="claude-opus-5-6")
    assert opus["fallbacks"] == "default" and opus["betas"] == ["server-side-fallback-2026-07-01"]


def test_parse_reads_json_and_names_unusable_replies():
    ok = answer.parse(reply({"refused": False, "answer": "Austen [1].", "citations": [1]}))
    assert ok["answer"] == "Austen [1]." and ok["citations"] == [1] and "error" not in ok
    assert ok["cost_usd"] == pytest.approx((1000 * 0.10 + 200 * 0.50) / 1e6)
    opus = answer.parse(reply({"refused": True, "answer": "", "citations": []}, model="claude-opus-4-8"), "claude-opus-5-6")
    assert opus["model"] == "claude-opus-4-8" and opus["cost_usd"] == pytest.approx((1000 * 4 + 200 * 20) / 1e6)
    assert answer.parse(reply("{}", stop_reason="refusal"))["error"] == "stop_reason refusal"
    assert answer.parse(reply("not json"))["error"] == "reply is not JSON"


def test_ask_retries_once_after_a_schema_failure():
    client = FakeClient([reply("", stop_reason="schema_enforcement_failed"),
                         reply({"refused": True, "answer": "Missing.", "citations": []})])
    record = answer.ask(client, "q?", [{"title": "t", "text": "x"}])
    assert len(client.requests) == 2 and record["refused"] is True and "latency_ms" in record


def test_choose_run_and_evidence_removed_pairs():
    rows = [{"method": "bge-m3", "tune ndcg@10": 0.9},
            {"method": "bge-m3 + rerank", "tune ndcg@10": 0.80},
            {"method": "hybrid + rerank", "tune ndcg@10": 0.82}]
    assert answer.choose_run(rows) == "hybrid + rerank"
    pairs = answer.evidence_removed_pairs(["a", "b", "c", "d"])
    assert sorted(pairs) == ["a", "b", "c", "d"] and sorted(pairs.values()) == ["a", "b", "c", "d"]
    assert all(q != other for q, other in pairs.items())


PASSAGES = [
    {"docid": "1#0", "title": "Pride and Prejudice", "text": "novel by Jane Austen", "source": "labelled"},
    {"docid": "2#0", "title": "Iceland", "text": "island country in the Atlantic", "source": "labelled"},
    {"docid": "3#0", "title": "Volcano", "text": "rupture in the crust", "source": "labelled"},
    {"docid": "4#0", "title": "Comet", "text": "icy body in space", "source": "random"},
]
TOPICS = {"q1": "Who wrote the novel?", "q2": "Which island country?", "q3": "What is a rupture?", "q4": "What icy body?"}
QRELS = {"q1": {"1#0": 1}, "q2": {"2#0": 1}, "q3": {"3#0": 1}, "q4": {"4#0": 1}}
RUNS = {"q1": ["1#0", "4#0"], "q2": ["2#0", "4#0"], "q3": ["3#0", "4#0"], "q4": ["4#0", "1#0"]}


@pytest.fixture
def fake_dataset(tmp_path, monkeypatch):
    sub = "tiny"
    (tmp_path / "processed" / sub).mkdir(parents=True)
    (tmp_path / "processed" / sub / "passages.jsonl").write_text("".join(json.dumps(p) + "\n" for p in PASSAGES))
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "qrels.tsv").write_text(
        "".join(f"{q} Q0 {d} {l}\n" for q, docs in QRELS.items() for d, l in docs.items()))
    (tmp_path / "raw" / "topics.tsv").write_text("".join(f"{q}\t{t}\n" for q, t in TOPICS.items()))
    out = tmp_path / "results" / sub
    out.mkdir(parents=True)
    (out / "stage7_rerank.json").write_text(json.dumps({"rows": [
        {"method": "bge-m3 + rerank", "tune ndcg@10": 0.9}, {"method": "hybrid + rerank", "tune ndcg@10": 0.8}]}))
    (out / "stage7_reranked_runs.json").write_text(json.dumps({"runs": {"bge-m3 + rerank": RUNS, "hybrid + rerank": {}}}))
    manifest = {"files": {"qrels-dev": {"path": "raw/qrels.tsv"}, "topics-dev": {"path": "raw/topics.tsv"}}}
    monkeypatch.setattr(answer, "dataset_dir", lambda name: tmp_path)
    monkeypatch.setattr(answer, "load_manifest", lambda name: manifest)
    monkeypatch.setattr(answer, "N_TUNE", 2)
    return sub, out


def test_run_answers_summarises_both_conditions_and_resumes(fake_dataset):
    sub, out = fake_dataset
    client = FakeClient()
    result = answer.run_answers("fake", sub, client=client)
    assert result["retrieval"] == "bge-m3 + rerank" and result["complete"] is True
    assert len(client.requests) == 4 + 2  # every question, plus the 2 held-out questions with evidence removed
    rows = {(r["condition"], r["split"]): r for r in result["rows"]}
    retrieved = rows[("retrieved", "tune")]
    assert retrieved["refused"] == 0.0 and retrieved["answers citing a relevant passage"] == 1.0
    assert retrieved["answers with valid citations"] == 1.0
    assert rows[("evidence removed", "heldout")]["refused"] == 1.0
    assert result["model"] == "claude-haiku-5-5" and rows[("retrieved", "tune")]["served_by_fallback"] == 0
    assert result["cost_usd"] == pytest.approx(6 * (1000 * 0.10 + 200 * 0.50) / 1e6)
    assert len((out / "stage8_answers.jsonl").read_text().splitlines()) == 6

    again = FakeClient()
    assert answer.run_answers("fake", sub, client=again)["skipped"] is True and again.requests == []


def test_run_answers_sends_only_missing_questions_and_stops_at_the_budget(fake_dataset):
    sub, out = fake_dataset
    first = FakeClient()
    answer.run_answers("fake", sub, client=first, max_usd=0.0)
    assert first.requests == []  # budget already reached before the first call
    partial = answer.run_answers("fake", sub, client=FakeClient(), limit=1)
    assert partial["replies"] == 2 + 1
    with pytest.raises(ValueError, match="other settings"):  # never drops paid replies silently
        answer.run_answers("fake", sub, client=FakeClient())
    rest = FakeClient()
    answer.run_answers("fake", sub, client=rest, tag="full")  # its own files; the limited run is kept
    assert len(rest.requests) == 6 and (out / "stage8_answers_full.jsonl").exists()
    assert len((out / "stage8_answers.jsonl").read_text().splitlines()) == 3
    forced = FakeClient()
    answer.run_answers("fake", sub, client=forced, force=True)
    assert len(forced.requests) == 6
    with pytest.raises(ValueError, match="no price"):
        answer.run_answers("fake", sub, client=FakeClient(), model="claude-unknown")

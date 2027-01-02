"""Tests for linking OHR-Bench questions to pages and sorting pages by kind."""

import pytest

from steadyrag.datasets.ohrbench import count_chars, link_questions, page_kind


def question(id_, doc, pages):
    return {
        "ID": id_, "doc_name": doc, "questions": "?", "answers": "a", "evidence_source": "chart",
        "answer_form": "String", "doc_type": "finance", "evidence_context": "e", "evidence_page_no": pages,
    }


def test_page_numbers_become_page_ids():
    questions, dropped = link_questions([question("q", "finance/a b", 0)], {"finance/a b#0"})
    assert questions[0]["pages"] == ["finance/a b#0"] and dropped == []


def test_several_pages_are_all_kept_once():
    questions, _ = link_questions([question("q", "d", [3, 1, 3])], {"d#1", "d#3"})
    assert questions[0]["pages"] == ["d#3", "d#1"]


def test_evidence_is_always_a_list():
    one, several = question("q", "d", 1), {**question("r", "d", [1, 2]), "evidence_context": ["e", "f"]}
    questions, _ = link_questions([one, several], {"d#1", "d#2"})
    assert [q["evidence"] for q in questions] == [["e"], ["e", "f"]]


def test_question_with_any_missing_page_is_dropped():
    raw = [question("gone", "x", 0), question("half", "d", [1, 9]), question("empty", "d", [])]
    assert link_questions(raw, {"d#1"}) == ([], ["gone", "half", "empty"])


@pytest.mark.parametrize(
    "chars, share, kind",
    [(0, 1.0, "no-text"), (19, 0, "no-text"), (20, 0, "sparse"), (100, 0.8, "digital"), (100, 0.9, "text-over-image")],
)
def test_page_kind(chars, share, kind):
    assert page_kind(chars, share) == kind


def test_whitespace_is_not_counted():
    assert count_chars(" a\r\n b\t") == 2

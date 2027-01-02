"""Tests for choosing each page's text and flagging pages for review."""

import pytest

from steadyrag.parsing.combined import combine, review_reason

RUN = {"d#0": {"mode": "layout"}, "d#1": {"mode": "full", "text": "scan"}, "d#2": {"mode": "full", "error": "x"}}


def test_stored_text_wins_wherever_it_exists():
    rows = combine([{"page_id": i} for i in RUN], {"d#0": "stored", "d#1": "", "d#2": ""}, RUN)
    assert [(r["text"], r["source"]) for r in rows] == [("stored", "stored"), ("scan", "docling"), ("", "docling")]


def test_a_page_missing_from_the_run_is_an_error():
    with pytest.raises(KeyError):
        combine([{"page_id": "d#9"}], {"d#9": "stored"}, RUN)


@pytest.mark.parametrize("row, blank, reason", [
    ({"error": "x"}, False, "failed"),
    ({"text": " ", "ocr_score": None}, True, None),
    ({"text": "", "ocr_score": None}, False, "nothing read"),
    ({"text": "a", "ocr_score": 0.9}, False, "low confidence"),
    ({"text": "a", "ocr_score": 0.97}, False, None),
    ({"text": "a", "ocr_score": None}, False, None),
])
def test_review_reason(row, blank, reason):
    assert review_reason({"page_id": "d#0", **row}, lambda _: blank) == reason

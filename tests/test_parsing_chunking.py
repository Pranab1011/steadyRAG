"""Tests for the plain parser's clean-up and for cutting pages into chunks."""

import pytest

from steadyrag.chunking import fixed_chunks
from steadyrag.parsing.stored_text import clean


def words(text):
    return len(text.split())


@pytest.mark.parametrize(
    "raw, cleaned",
    [
        ("Jo\x02seph was ille\x02gal", "Joseph was illegal"),
        ("one\r\ntwo\x07 ", "one\ntwo"),
        ("a\tb", "a\tb"),
        ("\x02\x03", ""),
    ],
)
def test_clean(raw, cleaned):
    assert clean(raw) == cleaned


def test_chunks_stay_within_size_overlap_and_keep_their_page():
    text = " ".join(f"w{i}" for i in range(100))
    chunks = fixed_chunks([{"page_id": "d#0", "text": text}, {"page_id": "d#1", "text": "short"}], 30, 10, count=words)
    first = [c for c in chunks if c["pages"] == ["d#0"]]
    assert all(words(c["text"]) <= 30 for c in chunks)
    assert first[0]["text"].split()[-10:] == first[1]["text"].split()[:10]
    assert {w for c in first for w in c["text"].split()} == set(text.split())
    assert chunks[-1] == {"docid": "d#1/0", "pages": ["d#1"], "text": "short"}


def test_empty_page_gives_no_chunks():
    assert fixed_chunks([{"page_id": "d#0", "text": ""}], 30, 10, count=words) == []

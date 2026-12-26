"""Tests for the tuning / held-out question split."""

import pytest

from steadyrag.eval.split import split_questions

IDS = [str(i) for i in range(799)]


def test_sizes_and_no_overlap():
    tune, heldout = split_questions(IDS, 400)
    assert len(tune) == 400 and len(heldout) == 399
    assert not set(tune) & set(heldout)
    assert set(tune) | set(heldout) == set(IDS)


def test_same_split_whatever_the_input_order():
    assert split_questions(IDS, 400) == split_questions(list(reversed(IDS)), 400)


def test_split_is_not_just_the_first_ids():
    tune, _ = split_questions(IDS, 400)
    assert set(tune) != set(IDS[:400])


def test_bad_size_raises():
    with pytest.raises(ValueError):
        split_questions(IDS, 799)

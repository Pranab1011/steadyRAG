"""Tests for judging answers blind."""

from steadyrag.eval.verdicts import exact, key, outcome, to_read

Q = {"id": "q", "answer": "$278,600.00", "pages": ["d#0"]}


def reply(short, refused=False):
    return {"id": "q", "short_answer": short, "answer": short, "refused": refused}


def test_exact_ignores_format_but_not_value_sign_or_extra_words():
    assert exact("278600.00", "$278,600.00") and exact("Ohio", "ohio.")
    assert not exact("278,601", "$278,600.00")
    assert not exact("-5", "5") and not exact("600 videos", "600") and not exact("", "")


def test_only_new_inexact_answers_are_read_and_no_setup_is_named():
    replies = {"a": {"q": reply("About 278,600")}, "b": {"q": reply("about  278,600")}, "c": {"q": reply("$278,600.00")},
               "d": {"q": reply("", refused=True)}}
    rows = to_read(replies, {"q": Q}, {})
    assert len(rows) == 1 and set(rows[0]) == {"id", "short_answer", "answer"}
    assert not to_read(replies, {"q": Q}, {key("q", "about 278,600"): {"verdict": "correct"}})


def test_outcomes():
    verdicts = {key("q", "about 278,600"): {"verdict": "correct"}}
    assert outcome(reply("About 278,600"), Q, verdicts) == "correct"
    assert outcome(reply("", refused=True), Q, {}) == "refused"
    assert outcome(None, Q, {}) == "error"


def test_checked_score_goes_by_the_page_where_the_key_is_wrong():
    from steadyrag.eval.verdicts import checked

    verdicts = {key("q", "82.2"): {"verdict": "key wrong"}}
    assert checked({"q": "key wrong"}, [Q], verdicts) == {"q": True}
    assert checked({"q": "correct"}, [Q], verdicts) == {"q": False}
    assert checked({"q": "correct"}, [Q], {}) == {"q": True}

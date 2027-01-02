"""Tests for reading tables and scoring parsed pages."""

import pytest

from steadyrag.eval.parsing import evidence_readable, rows_kept, score_page, table_f1, word_scores, words
from steadyrag.parsing.tables import html_tables, latex_tables, to_markdown

LATEX = r"""Intro
\begin{tabular}{|l|c|c|}
\hline \multicolumn{3}{|c|}{ Net sales } \\
\hline Region & 2020 & 2021 \\
 Asia \& Pacific & \$ 1,200 & $40 \%$ \\
\end{tabular}"""
ROWS = [["Net sales", "", ""], ["Region", "2020", "2021"], ["Asia & Pacific", "1,200", "40%"]]


def test_latex_and_html_give_the_same_cells():
    html = ("<table><tr><td colspan='3'>Net sales</td></tr><tr><th>Region</th><th>2020</th><th>2021</th></tr>"
            "<tr><td>Asia &amp; Pacific</td><td>1,200</td><td>40%</td></tr></table>")
    assert html_tables(html) == [ROWS]
    assert table_f1(latex_tables(LATEX), [ROWS]) == pytest.approx(1)


def test_words_ignore_latex_and_commas():
    assert words(r"$\mathbf{\$ 1,234.5}$ Café_x") == ["1234.5", "café", "x"]
    assert words(LATEX) == ["intro", "net", "sales", "region", "2020", "2021", "asia", "pacific", "1200", "40"]


def test_word_scores():
    assert word_scores("a b c d", "a b c d") == {"words found": 1, "words right": 1, "order": 1}
    assert word_scores("a b c d", "a b") == pytest.approx({"words found": 0.5, "words right": 1, "order": 2 / 3})
    assert word_scores("a b", "") == {"words found": 0, "words right": 0, "order": 0}
    assert word_scores("a b c d", "d c b a")["order"] < 0.5
    assert word_scores("a b <chart>c d</chart>", "a b c") == pytest.approx({"words found": 1, "words right": 1, "order": 0.8})


def test_chart_evidence_counts():
    chart = ["<chart> Apr & 96 </chart>"]
    assert evidence_readable(chart, "Apr was 96") and not evidence_readable(chart, "")
    with pytest.raises(ValueError):
        evidence_readable(["$$"], "anything")


def test_swapped_columns_lower_the_table_score():
    swapped = [[r[0], r[2], r[1]] for r in ROWS]
    assert 0 < table_f1([ROWS], [swapped]) < 1
    assert table_f1([ROWS], []) == 0


def test_rows_kept_needs_label_and_number_on_one_line():
    tables = latex_tables(LATEX)
    assert rows_kept(tables, to_markdown(ROWS)) == 1
    assert rows_kept(tables, "Region 2020 2021\nAsia Pacific\n1,200\n40%") == pytest.approx(0.5)
    assert rows_kept([[["only", "words"]]], "only words") is None


def test_score_page_includes_only_what_applies():
    page = {"text": to_markdown(ROWS), "tables": [ROWS]}
    assert set(score_page("plain text", page)) == {"words found", "words right", "order"}
    full = score_page(LATEX, page, [["Asia Pacific 1,200"], ["Europe 7"]])
    assert full["table cells"] == 1 and full["rows kept"] == 1 and full["evidence"] == 0.5

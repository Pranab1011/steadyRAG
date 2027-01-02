"""Tables as rows of cell texts, read from the LaTeX and HTML that references and parsers use."""

import re
from html.parser import HTMLParser

Table = list[list[str]]


def latex_tables(text: str) -> list[Table]:
    """Every tabular block. A cell spanning n columns is followed by n-1 empty cells."""
    tables = []
    for body in re.findall(r"\\begin\{tabular\}(.*?)\\end\{tabular\}", text, re.S):
        body = re.sub(r"^\s*(\[\w\])?\s*\{(?:[^{}]|\{[^{}]*\})*\}", "", body)  # the column format
        body = re.sub(r"\\(hline|toprule|midrule|bottomrule)\b|\\c(mid|)(rule|line)(\(\w+\))?\{[^}]*\}", " ", body)
        rows = [_latex_cells(row) for row in re.split(r"\\\\", body)]
        if rows := [r for r in rows if any(c.strip() for c in r)]:
            tables.append(rows)
    return tables


def _latex_cells(row: str) -> list[str]:
    cells = []
    for cell in re.split(r"(?<!\\)&", row):
        span = re.search(r"\\multicolumn\{(\d+)\}", cell)
        cells += [cell] + [""] * (int(span.group(1)) - 1 if span else 0)
    return cells


class _HTMLTables(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tables: list[Table] = []
        self.in_cell, self.span = False, 1

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.tables.append([])
        elif tag == "tr" and self.tables:
            self.tables[-1].append([])
        elif tag in ("td", "th") and self.tables and self.tables[-1]:
            self.tables[-1][-1].append("")
            self.in_cell, self.span = True, int(dict(attrs).get("colspan") or 1)

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.in_cell:
            self.tables[-1][-1] += [""] * (self.span - 1)
            self.in_cell = False

    def handle_data(self, data):
        if self.in_cell:
            self.tables[-1][-1][-1] += data


def html_tables(text: str) -> list[Table]:
    parser = _HTMLTables()
    parser.feed(text)
    return [t for t in parser.tables if any(any(c.strip() for c in row) for row in t)]


def to_markdown(table: Table) -> str:
    """One line per row, so a row's label and its values stay together in the page text."""
    return "\n".join("| " + " | ".join(" ".join(c.split()) for c in row) + " |" for row in table)

"""Contextual retrieval: a line in front of each chunk that says where it comes from.

A chunk cut from a report often doesn't say which company, period or section it belongs to,
so search can't tell it from its neighbours. Haiku reads the start of the document, the end
of the page before and the page itself, and writes one line for each of the page's chunks.
The line goes in front of the chunk's text for BM25, the embedding and the reranker.

One call covers a whole page, so the page is paid for once and not once per chunk.
Records are appended to a log as they arrive, so a rerun only asks about missing pages,
and a run stops at its spending limit.

Output: data/<dataset>/chunks/<name>-context/chunks.jsonl. "text" is the line and the chunk
together; "context" is the line alone, so an answer can use the chunk without it.

Usage:
  python -m steadyrag.contextual stored-docling-fixed512-64-pictures [--documents list.json] [--max-usd 1]
With --documents, only those documents go in, and <name>-documents holds the same chunks
without the lines, to compare against.
"""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from steadyrag.answer import cost_usd, load_records, send_all
from steadyrag.datasets import dataset_dir
from steadyrag.datasets.goldset import document
from steadyrag.datasets.ohrbench import NAME, load_jsonl, write_jsonl

MODEL = "claude-haiku-5-5"
EFFORT = "low"
MAX_TOKENS = 6000
MAX_USD = 0.6
WORKERS = 16
OPENING = 2500  # characters from the start of the document
BEFORE = 800  # characters from the end of the page before

SYSTEM = """You write context lines for a search engine. A document was cut into pages and each page into chunks. Someone searching sees one chunk without the rest of the document, so the line must say where it comes from.

You get the start of the document, the end of the page before, and one page cut into numbered chunks. For every chunk write one line of at most 35 words that gives:
- the document: who it is from or about, what kind of document it is, and its period or date, if the text says so;
- the section or table the chunk belongs to, and what this chunk covers that the page's other chunks don't;
- what its pointing words stand for, such as "the Company", "the plan" or a table whose title is in another chunk.

Use only what the text says; if the company, date or section isn't given, leave it out. Don't repeat figures from the chunk. If a chunk is unreadable, name only the document. Start with the document's name. Never write "this chunk", chunk numbers, "continued" or "previous page": each line is read on its own."""

SCHEMA = {
    "type": "object",
    "properties": {
        "lines": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"chunk": {"type": "integer"}, "context": {"type": "string"}},
                "required": ["chunk", "context"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["lines"],
    "additionalProperties": False,
}


def build_jobs(chunks: list[dict], pages: list[dict]) -> list[dict]:
    """One job per page that has chunks: {"id": page ID, "docids", "message"}."""
    text_of = {p["page_id"]: p["text"] for p in pages}
    in_document = defaultdict(list)
    for page in text_of:
        in_document[document(page)].append(page)
    for ids in in_document.values():
        ids.sort(key=lambda p: int(p.rsplit("#", 1)[1]))
    by_page = defaultdict(list)
    for chunk in chunks:
        by_page[chunk["pages"][0]].append(chunk)
    jobs = []
    for page, rows in by_page.items():
        ids = in_document[document(page)]
        place = ids.index(page)
        opening = "\n".join(text_of[p] for p in ids[:3])[:OPENING] if place else ""
        before = text_of[ids[place - 1]][-BEFORE:] if place else ""
        numbered = "\n".join(f'<chunk number="{n}">\n{c["text"]}\n</chunk>' for n, c in enumerate(rows, 1))
        jobs.append({
            "id": page,
            "docids": [c["docid"] for c in rows],
            "message": f"<document_start>\n{opening}\n</document_start>\n<page_before>\n{before}\n</page_before>\n"
                       f"<page>\n{numbered}\n</page>\nNumber of chunks, and so of lines: {len(rows)}",
        })
    return jobs


def write_lines(client, job: dict) -> dict:
    """{"id", "cost_usd", "lines": {chunk ID: line}}, or an error if any chunk got no line."""
    response = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=SYSTEM,
        messages=[{"role": "user", "content": job["message"]}],
        output_config={"effort": EFFORT, "format": {"type": "json_schema", "schema": SCHEMA}},
    )
    usage = response.usage
    out = {"id": job["id"], "cost_usd": round(cost_usd(MODEL, usage.input_tokens, usage.output_tokens), 7),
           "tokens": [usage.input_tokens, usage.output_tokens]}
    if response.stop_reason != "end_turn":
        return {**out, "error": f"stop_reason {response.stop_reason}"}
    try:
        reply = json.loads(next((b.text for b in reversed(response.content) if b.type == "text"), ""))
    except json.JSONDecodeError:
        return {**out, "error": "reply is not JSON"}
    lines = {row["chunk"]: " ".join(row["context"].split()) for row in reply["lines"]}
    wanted = range(1, len(job["docids"]) + 1)
    if set(lines) != set(wanted) or not all(lines.values()):
        return {**out, "error": f"lines for chunks {sorted(lines)}, wanted {len(job['docids'])}"}
    return {**out, "lines": {job["docids"][n - 1]: lines[n] for n in wanted}}


def write_all(jobs: list[dict], log: Path, max_usd: float = MAX_USD, client=None) -> list[dict]:
    """Ask about the pages with no good record yet, twice if needed; return the good records."""
    settings = json.dumps([MODEL, EFFORT, MAX_TOKENS, OPENING, BEFORE, SYSTEM, SCHEMA], sort_keys=True)
    config = hashlib.sha256(settings.encode()).hexdigest()[:16]
    records = load_records(log, config)
    for _ in range(2):
        done = {r["id"] for r in records if "error" not in r}
        todo = [j for j in jobs if j["id"] not in done]
        if not todo:
            break
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        print(f"{len(todo)} calls to {MODEL}, stops at ${max_usd}", flush=True)
        send_all(todo, lambda j: {"config": config, **write_lines(client, j)}, log, records, max_usd, WORKERS)
    return [r for r in records if "error" not in r]


def add_lines(chunks: list[dict], records: list[dict]) -> list[dict]:
    lines = {docid: line for r in records for docid, line in r["lines"].items()}
    if missing := [c["docid"] for c in chunks if c["docid"] not in lines]:
        raise ValueError(f"{len(missing)} chunks have no context line, such as {missing[0]}")
    return [{**c, "text": f"{lines[c['docid']]}\n\n{c['text']}", "context": lines[c["docid"]]} for c in chunks]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("chunks")
    parser.add_argument("--documents", type=Path)
    parser.add_argument("--max-usd", type=float, default=MAX_USD)
    args = parser.parse_args()
    root = dataset_dir(NAME)
    chunks = load_jsonl(root / "chunks" / args.chunks / "chunks.jsonl")
    name = args.chunks
    if args.documents:
        chosen = set(json.loads(args.documents.read_text()))
        chunks = [c for c in chunks if document(c["pages"][0]) in chosen]
        name += "-documents"
        (root / "chunks" / name).mkdir(parents=True, exist_ok=True)
        write_jsonl(root / "chunks" / name / "chunks.jsonl", chunks)
    jobs = build_jobs(chunks, load_jsonl(root / "parsed" / "stored-docling" / "pages.jsonl"))
    records = write_all(jobs, root / "context" / f"{args.chunks}.jsonl", args.max_usd)
    print(f"{len(records)} pages have lines; ${sum(r['cost_usd'] for r in records):.4f}")
    out = root / "chunks" / f"{name}-context"
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "chunks.jsonl", add_lines(chunks, records))
    print(f"{out.name}: {len(chunks)} chunks")


if __name__ == "__main__":
    main()

"""Phase 1's answers: cited answers from page chunks, with the original pictures.

Setups, all using the same saved search results (512-token chunks and picture descriptions):
- text:      the first 2,000 tokens of results, picture descriptions as text only;
- pictures:  the same, with the original picture next to each description;
- text-4000, pictures-4000: the same two with 4,000 tokens;
- right-page: the question's own pages in full, with their pictures. No search, so what it
  gets wrong is the answering model's doing, or the answer key's.
With --remove-evidence, each question gets another question's results: it should refuse.

The reply is JSON: {"refused", "short_answer", "answer", "citations"}. The short answer is
only the value or phrase asked for, which is what gets judged (steadyrag.eval.verdicts).
Each source names its file and page, as any document system would know them.

Replies are appended to a log as they arrive, so a rerun only asks what is missing, and a
run stops at its spending limit. Logs: data/<dataset>/answers/<split>-<setup>.jsonl

Usage: python -m steadyrag.page_answers pictures [--split tune] [--limit 5] [--remove-evidence 50]
"""

import argparse
import base64
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from steadyrag.answer import cost_usd, load_records, send_all
from steadyrag.datasets import dataset_dir
from steadyrag.datasets.ohrbench import NAME, load_jsonl
from steadyrag.eval.context import SETS, fill, load_options
from steadyrag.pictures import cut_all

MODEL = "claude-haiku-5-5"
EFFORT = "medium"
MAX_TOKENS = 8000
MAX_USD = 0.5
MAX_PICTURES = 6  # per question, the best ranked
WORKERS = 12
CHUNKS = SETS["512"]
SETUPS = {  # name: (token budget, send the pictures)
    "text": (2000, False),
    "pictures": (2000, True),
    "text-4000": (4000, False),
    "pictures-4000": (4000, True),
    "right-page": (None, True),
}

SYSTEM = """You answer questions about a collection of documents, using only the numbered sources in the user's message. Each source names its file and page. Some sources describe a picture from the page, and the picture itself may follow the description.

- If the sources contain the answer, put only the value, name or phrase asked for in "short_answer", with its unit, and one to three sentences in "answer" that cite each source used by its number, like [2]. List those numbers in "citations".
- You may calculate or compare using values from the sources. When a picture and its description disagree, trust the picture.
- Check that a source is about the company, document and period the question asks about.
- If the sources don't contain enough to answer, set "refused" to true, leave "short_answer" and "citations" empty, and say in one sentence in "answer" what is missing. Don't answer from your own knowledge."""

SCHEMA = {
    "type": "object",
    "properties": {
        "refused": {"type": "boolean"},
        "short_answer": {"type": "string"},
        "answer": {"type": "string"},
        "citations": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["refused", "short_answer", "answer", "citations"],
    "additionalProperties": False,
}


def label(page_id: str) -> str:
    file, page = page_id.rsplit("#", 1)
    return f"file {file}, page {int(page) + 1}"


def content(question: str, sources: list[dict], pictures: dict[str, bytes]) -> list[dict]:
    """The message: sources in ranked order, a picture right after its description, the question last."""
    blocks, sent = [], 0
    for n, source in enumerate(sources, 1):
        kind = "picture description, " if "picture" in source else ""
        blocks.append({"type": "text", "text": f"[{n}] ({kind}{label(source['pages'][0])})\n{source['text']}"})
        png = pictures.get(source.get("picture"))
        if png and sent < MAX_PICTURES:
            sent += 1
            blocks.append({"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                       "data": base64.b64encode(png).decode()}})
    return [*blocks, {"type": "text", "text": f"Question: {question}"}]


def request_for(question: str, sources: list[dict], pictures: dict[str, bytes], model: str = MODEL,
                effort: str = EFFORT) -> dict:
    return {
        "model": model,
        "max_tokens": MAX_TOKENS,
        "system": SYSTEM,
        "messages": [{"role": "user", "content": content(question, sources, pictures)}],
        "output_config": {"effort": effort, "format": {"type": "json_schema", "schema": SCHEMA}},
    }


def read_reply(response) -> dict:
    """The reply's fields, or {"error"} when it didn't finish or isn't JSON."""
    if response.stop_reason != "end_turn":
        return {"error": f"stop_reason {response.stop_reason}"}
    try:
        return json.loads(next((b.text for b in reversed(response.content) if b.type == "text"), ""))
    except json.JSONDecodeError:
        return {"error": "reply is not JSON"}


def answer_one(client, question: dict, sources: list[dict], pictures: dict[str, bytes]) -> dict:
    request = request_for(question["question"], sources, pictures)
    cost = 0.0
    for _ in range(2):  # a reply that fails the schema is asked once more
        response = client.messages.create(**request)
        cost += cost_usd(MODEL, response.usage.input_tokens, response.usage.output_tokens)
        if response.stop_reason != "schema_enforcement_failed":
            break
    out = {"id": question["id"], "sources": [s["docid"] for s in sources], "cost_usd": round(cost, 7),
           "tokens": [response.usage.input_tokens, response.usage.output_tokens]}
    reply = read_reply(response)
    if "error" in reply:
        return {**out, **reply}
    cited = [sources[n - 1]["pages"][0] for n in reply["citations"] if 1 <= n <= len(sources)]
    return {**out, **reply, "cited_pages": list(dict.fromkeys(cited)),
            "invalid_citations": len(reply["citations"]) - len(cited)}


def right_pages(question: dict, page_text: dict[str, str], pictures_on: dict[str, list[dict]]) -> list[dict]:
    return [
        source
        for page in question["pages"]
        for source in [{"docid": f"{page}/0", "pages": [page], "text": page_text[page]}, *pictures_on[page]]
        if source["text"].strip()
    ]


def sources_for(setup: str, questions: list[dict]) -> dict[str, list[dict]]:
    options, _, page_text = load_options({"512": CHUNKS})
    budget, _ = SETUPS[setup]
    if budget:
        return {q["id"]: fill(options["512"][q["id"]], budget) for q in questions}
    pictures_on = defaultdict(list)
    for chunk in load_jsonl(dataset_dir(NAME) / "chunks" / CHUNKS / "chunks.jsonl"):
        if "picture" in chunk:
            pictures_on[chunk["pages"][0]].append(chunk)
    return {q["id"]: right_pages(q, page_text, pictures_on) for q in questions}


def swap_evidence(sources: dict[str, list[dict]], questions: list[dict], n: int) -> tuple[list[dict], dict[str, list[dict]]]:
    """The first n questions, each with the sources of the question half the list away.

    Sources from the question's own document are taken out, so the answer isn't there."""
    from steadyrag.datasets.goldset import document

    half, swapped = len(questions) // 2, {}
    for i, q in enumerate(questions[:n]):
        own = {document(p) for p in q["pages"]}
        other = sources[questions[(i + half) % len(questions)]["id"]]
        swapped[q["id"]] = [s for s in other if document(s["pages"][0]) not in own]
    return questions[:n], swapped


def load_pictures(files: set[str]) -> dict[str, bytes]:
    crops = [c for c in load_jsonl(dataset_dir(NAME) / "parsed" / "stored-docling" / "crops.jsonl") if c["file"] in files]
    return dict(zip([c["file"] for c in crops], cut_all(crops))) if crops else {}


def run(setup: str, questions: list[dict], sources: dict[str, list[dict]], log: Path, max_usd: float = MAX_USD,
        client=None) -> list[dict]:
    settings = json.dumps([MODEL, EFFORT, MAX_TOKENS, MAX_PICTURES, SYSTEM, SCHEMA, setup, SETUPS[setup], CHUNKS], sort_keys=True)
    config = hashlib.sha256(settings.encode()).hexdigest()[:16]
    records = [r for r in load_records(log, config) if "error" not in r]
    done = {r["id"] for r in records}
    todo = [q for q in questions if q["id"] not in done]
    if todo:
        wanted = {s["picture"] for q in todo for s in sources[q["id"]] if "picture" in s} if SETUPS[setup][1] else set()
        pictures = load_pictures(wanted)
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        print(f"{len(todo)} calls to {MODEL}, {len(pictures)} pictures, stops at ${max_usd}", flush=True)
        send_all(todo, lambda q: {"config": config, **answer_one(client, q, sources[q["id"]], pictures)}, log, records, max_usd, WORKERS)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("setup", choices=SETUPS)
    parser.add_argument("--split", choices=["tune", "heldout"], default="tune")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--remove-evidence", type=int, default=0, metavar="N")
    args = parser.parse_args()
    root = dataset_dir(NAME)
    questions = [q for q in load_jsonl(root / "goldset" / "gold.jsonl") if q["split"] == args.split]
    sources, name = sources_for(args.setup, questions), f"{args.split}-{args.setup}"
    if args.remove_evidence:
        questions, sources = swap_evidence(sources, questions, args.remove_evidence)
        name += "-no-evidence"
    records = run(args.setup, questions[: args.limit], sources, root / "answers" / f"{name}.jsonl")
    good = [r for r in records if "error" not in r]
    print(f"{name}: {len(good)} replies, {len(records) - len(good)} errors, {sum(r['refused'] for r in good)} refused, "
          f"{sum(r['invalid_citations'] for r in good)} invalid citations; average tokens "
          f"{[round(sum(r['tokens'][i] for r in good) / len(good)) for i in (0, 1)]}; ${sum(r['cost_usd'] for r in records):.4f}")


if __name__ == "__main__":
    main()

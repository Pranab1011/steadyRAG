"""Phase 1, stage 2: choose the questions we score against, from OHR-Bench's 8,456.

1. Free filters. A question is dropped when:
   - its question, answer or evidence contains Chinese or Japanese text;
   - its evidence text can't be found on its labelled pages (under EVIDENCE_FOUND of the
     evidence's words are there), because later stages score chunks by that evidence;
   - it is labelled 'chart' but its evidence isn't mainly inside a chart on the page.
2. Candidates. Up to CANDIDATES per type, spread over pages and documents.
3. Vagueness check. Haiku sees only the question and the document's domain, and decides
   whether the question says enough to point at one document among 1,261.
4. Selection. Questions judged clear are divided into two halves by document, so no
   document has questions in both, then QUOTAS are drawn from each half. Near duplicates
   on the same page are skipped.

Order within a type comes from a hash of the question ID, so every step is repeatable.

Outputs in data/ohr-bench/goldset/: candidates.jsonl, checks.jsonl (every Haiku reply),
gold.jsonl (the chosen questions, with their split), plus candidates_info.json and gold_info.json.
The chosen IDs also go to labels/ohr-bench/gold_ids.csv, which is in git: data/ is not,
and Haiku's verdicts can't be reproduced exactly.

Usage (needs ANTHROPIC_API_KEY for check, and scikit-learn for select):
  python -m steadyrag.datasets.goldset candidates
  python -m steadyrag.datasets.goldset check [--ids FILE] [--max-usd 0.5]
  python -m steadyrag.datasets.goldset select
"""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from steadyrag.answer import cost_usd, estimate_usd, load_records, send_all, tokens_in
from steadyrag.datasets import REPO_ROOT, dataset_dir
from steadyrag.datasets.ohrbench import NAME, load_jsonl, write_jsonl

SALT = "steadyrag-goldset-v1"
GOLD_IDS = REPO_ROOT / "labels" / NAME / "gold_ids.csv"
EVIDENCE_FOUND = 0.8
NEAR_DUPLICATE = 0.6
# Chart questions sit on only 77 pages and are often vague, so every usable one is checked.
CANDIDATES = {"chart": 1000, "table": 400, "text": 350, "formula": 180, "multi": 130, "reading_order": 60}
CANDIDATES_PER_PAGE = {"chart": 1000}
CANDIDATES_PER_DOC = {"chart": 1000}
# Questions of each type in each half: 250 for tuning and 250 held out.
QUOTAS = {"table": 82, "text": 60, "chart": 48, "multi": 30, "formula": 20, "reading_order": 10}
GOLD_PER_PAGE = {"chart": 3}
GOLD_PER_DOC = {"chart": 10}

MODEL = "claude-haiku-5-5"
EFFORT = "low"
MAX_TOKENS = 1500
MAX_USD = 0.5
EST_OUTPUT_TOKENS = 120

SYSTEM = """You check questions for a search test. The search covers a mixed collection of 1,261 documents: annual and quarterly reports of many companies, contracts, court filings, research papers, textbooks, manuals, newspapers and government papers. Each question was written by someone looking at one page, so some questions only make sense with that page open.

Decide whether the question, on its own, says enough to point at one document in the collection.

clear: it names something specific that few documents would share, such as a company, person, place, product, project, named model, law or event, or it describes a distinctive subject in enough detail.
vague: many documents could fit, or it depends on the page being open. Typical signs: a general financial or statistical question with no company or subject ("What was total revenue in 2021?"), or pointing words such as "the chart", "the company", "the agreement", "the countries listed" with nothing else to identify them. Dates and numbers alone do not make a question clear.

First write in "identifies" the words in the question that point at one document, or "nothing". Then give the verdict."""

SCHEMA = {
    "type": "object",
    "properties": {
        "identifies": {"type": "string"},
        "verdict": {"type": "string", "enum": ["clear", "vague"]},
    },
    "required": ["identifies", "verdict"],
    "additionalProperties": False,
}


def document(page: str) -> str:
    return page.rsplit("#", 1)[0]


def order_key(question_id: str) -> str:
    return hashlib.sha256(f"{SALT}:{question_id}".encode()).hexdigest()


def has_cjk(text: str) -> bool:
    return bool(re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", text))


def content_words(text: str) -> set[str]:
    """Words of three letters or more and whole numbers, without LaTeX commands."""
    return set(re.findall(r"[a-z]{3,}|\d+", re.sub(r"\\[a-zA-Z]+", " ", text.lower())))


def found_share(evidence: set[str], text: str) -> float:
    return len(evidence & content_words(text)) / len(evidence) if evidence else 0.0


def drop_reason(question: dict, references: dict[str, str]) -> str | None:
    """Why a question can't be used, or None."""
    evidence_text = " ".join(question["evidence"])
    if has_cjk(question["question"] + question["answer"] + evidence_text):
        return "not English"
    evidence = content_words(evidence_text)
    reference = " ".join(references[p] for p in question["pages"])
    if len(evidence) < 2 or found_share(evidence, reference) < EVIDENCE_FOUND:
        return "evidence not found on its page"
    if question["type"] == "chart":
        in_charts = found_share(evidence, " ".join(re.findall(r"<chart>(.*?)</chart>", reference, re.S)))
        elsewhere = found_share(evidence, re.sub(r"<chart>.*?</chart>", " ", reference, flags=re.S))
        if in_charts < EVIDENCE_FOUND or in_charts <= elsewhere:
            return "chart question answered outside the chart"
    return None


def near_duplicate(a: dict, b: dict) -> bool:
    """Same first evidence page and mostly the same words, so both test the same thing."""
    x, y = content_words(a["question"]), content_words(b["question"])
    return a["pages"][0] == b["pages"][0] and len(x & y) >= NEAR_DUPLICATE * len(x | y)


def take(questions: list[dict], n: int, per_page: int, per_doc: int, chosen: list[dict] | None = None) -> list[dict]:
    """Up to n questions in hash order, limited per first evidence page and per document.

    Given `chosen` (the gold set so far), near duplicates of it and of each other are skipped.
    """
    pages, docs, out = Counter(), Counter(), []
    for q in sorted(questions, key=lambda q: order_key(q["id"])):
        page = q["pages"][0]
        if len(out) == n:
            break
        if chosen is not None and any(near_duplicate(q, other) for other in chosen + out):
            continue
        if pages[page] < per_page and docs[document(page)] < per_doc:
            pages[page] += 1
            docs[document(page)] += 1
            out.append(q)
    return out


def pick_candidates(questions: list[dict], references: dict[str, str]) -> tuple[list[dict], dict]:
    reasons, usable, seen = Counter(), {}, set()
    for q in questions:
        text = " ".join(q["question"].lower().split())
        reason = drop_reason(q, references) or ("repeated question" if text in seen else None)
        seen.add(text)
        if reason:
            reasons[reason] += 1
        else:
            usable.setdefault(q["type"], []).append(q)
    chosen = [
        q
        for kind, n in CANDIDATES.items()
        for q in take(usable.get(kind, []), n, CANDIDATES_PER_PAGE.get(kind, 2), CANDIDATES_PER_DOC.get(kind, 8))
    ]
    stats = {
        "dropped": dict(reasons),
        "usable": {kind: len(qs) for kind, qs in usable.items()},
        "candidates": dict(Counter(q["type"] for q in chosen)),
    }
    return chosen, stats


def user_message(question: dict) -> str:
    return f"Kind of document: {question['domain']}\nQuestion: {question['question']}"


def check_one(client, question: dict) -> dict:
    """Haiku's verdict for one question, or an error. A reply that fails the schema is asked once more."""
    request = {
        "model": MODEL,
        "max_tokens": MAX_TOKENS,
        "system": SYSTEM,
        "messages": [{"role": "user", "content": user_message(question)}],
        "output_config": {"effort": EFFORT, "format": {"type": "json_schema", "schema": SCHEMA}},
    }
    cost = 0.0
    for _ in range(2):
        response = client.messages.create(**request)
        cost += cost_usd(MODEL, response.usage.input_tokens, response.usage.output_tokens)
        if response.stop_reason != "schema_enforcement_failed":
            break
    out = {"id": question["id"], "cost_usd": round(cost, 7)}
    if response.stop_reason != "end_turn":
        return {**out, "error": f"stop_reason {response.stop_reason}"}
    text = next((b.text for b in reversed(response.content) if b.type == "text"), "")
    try:
        return {**out, **json.loads(text)}
    except json.JSONDecodeError:
        return {**out, "error": "reply is not JSON"}


def check(questions: list[dict], log: Path, max_usd: float = MAX_USD, client=None) -> list[dict]:
    """Check the questions that have no saved verdict yet; return every saved record."""
    settings = json.dumps([MODEL, EFFORT, MAX_TOKENS, SYSTEM, SCHEMA], sort_keys=True)
    config = hashlib.sha256(settings.encode()).hexdigest()[:16]
    records = [r for r in load_records(log, config) if "error" not in r]
    done = {r["id"] for r in records}
    todo = [q for q in questions if q["id"] not in done]
    if todo:
        tokens = sum(tokens_in(SYSTEM + user_message(q)) for q in todo)
        estimate = estimate_usd(MODEL, tokens, EST_OUTPUT_TOKENS * len(todo))
        print(f"{len(todo)} calls to {MODEL}: estimated ${estimate} (stops at ${max_usd})", flush=True)
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        send_all(todo, lambda q: {"config": config, **check_one(client, q)}, log, records, max_usd)
    return records


def halve_by_document(questions: list[dict], seed: int = 0) -> tuple[list[dict], list[dict]]:
    """Two halves with a similar mix of types and no document in both."""
    from sklearn.model_selection import StratifiedGroupKFold

    questions = sorted(questions, key=lambda q: order_key(q["id"]))
    folds = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=seed)
    first, second = next(
        folds.split(questions, [q["type"] for q in questions], [document(q["pages"][0]) for q in questions])
    )
    return [questions[i] for i in first], [questions[i] for i in second]


def select(clear: list[dict], quotas: dict[str, int] = QUOTAS) -> list[dict]:
    """The gold set: `quotas` questions of each type for 'tune' and again for 'heldout'."""
    gold = []
    for split, half in zip(["tune", "heldout"], halve_by_document(clear)):
        for kind, n in quotas.items():
            of_kind = [q for q in half if q["type"] == kind]
            chosen = take(of_kind, n, GOLD_PER_PAGE.get(kind, 2), GOLD_PER_DOC.get(kind, 5), gold)
            if len(chosen) < n:
                raise ValueError(f"only {len(chosen)} usable {kind} questions in the {split} half, need {n}")
            gold += [{**q, "split": split} for q in chosen]
    return gold


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["candidates", "check", "select"])
    parser.add_argument("--ids", type=Path, help="check only the question IDs listed in this file")
    parser.add_argument("--max-usd", type=float, default=MAX_USD)
    args = parser.parse_args()

    processed = dataset_dir(NAME) / "processed"
    out = dataset_dir(NAME) / "goldset"
    out.mkdir(parents=True, exist_ok=True)

    if args.step == "candidates":
        references = {p["page_id"]: p["reference"] for p in load_jsonl(processed / "pages.jsonl")}
        chosen, stats = pick_candidates(load_jsonl(processed / "questions.jsonl"), references)
        write_jsonl(out / "candidates.jsonl", chosen)
        (out / "candidates_info.json").write_text(json.dumps(stats, indent=2) + "\n")
        print(json.dumps(stats, indent=2))
    elif args.step == "check":
        questions = load_jsonl(out / "candidates.jsonl")
        if args.ids:
            wanted = set(args.ids.read_text().split())
            questions = [q for q in questions if q["id"] in wanted]
        records = check(questions, out / "checks.jsonl", args.max_usd)
        print(Counter(r.get("verdict", "error") for r in records), f"${sum(r['cost_usd'] for r in records):.4f}")
    else:
        verdicts = {r["id"]: r.get("verdict") for r in load_jsonl(out / "checks.jsonl")}
        candidates = load_jsonl(out / "candidates.jsonl")
        if unchecked := sum(q["id"] not in verdicts for q in candidates):
            raise SystemExit(f"{unchecked} candidates have no verdict yet; run check first")
        gold = select([q for q in candidates if verdicts[q["id"]] == "clear"])
        write_jsonl(out / "gold.jsonl", gold)
        GOLD_IDS.write_text("id,split\n" + "".join(f"{q['id']},{q['split']}\n" for q in gold))
        info = {"gold_sha256": hashlib.sha256((out / "gold.jsonl").read_bytes()).hexdigest()}
        for split in ["tune", "heldout"]:
            part = [q for q in gold if q["split"] == split]
            info[split] = {
                "questions": len(part),
                "documents": len({document(p) for q in part for p in q["pages"]}),
                "evidence_pages": len({p for q in part for p in q["pages"]}),
                "types": dict(Counter(q["type"] for q in part)),
                "domains": dict(Counter(q["domain"] for q in part)),
            }
        (out / "gold_info.json").write_text(json.dumps(info, indent=2) + "\n")
        print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()

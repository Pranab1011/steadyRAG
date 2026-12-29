"""Stage 10: an LLM judge for the stage 8 answers, checked against hand labels.

Every stage 8 reply (answers and refusals, both conditions) goes to claude-haiku-5-5
with the question, the five passages it was given and the reply. The judge returns JSON:
- answerable: do the passages, together, hold enough to answer the question?
- claims: the answer split into factual claims, each with
  supported (some passage states it) and cited_support (a passage the answer cites for
  it states it).
From those, per answer: faithful (every claim supported), citations correct (every claim
supported by a passage it cites); per refusal: wrongly refused (the judge finds it
answerable). Refusals have no claims.

Hand labels: export_labels() writes the replies a person should read: every held-out
refusal with a relevant passage in the top 5, every answer with no relevant passage in
the top 5 (both splits), and N_ORDINARY ordinary held-out answers so the judge is not
checked on hard cases only. The person fills three y/n columns, blind to the judge;
agreement() compares the two field by field (agreement rate and Cohen's kappa).

Decisions:
- Haiku at effort medium, JSON enforced by the API. A reply that fails the schema is
  asked once more, as in stage 8.
- The judge sees the passages numbered as the answerer saw them, and the answer's own
  citation numbers, so "cited" means the same thing to both.
- Resumable and budget-capped like stage 8 (answer.send_all): the estimate is printed
  first, replies are appended as they arrive, and sending stops at max_usd.
- One judge run per stage 8 file: --answers-tag haiku judges stage8_answers_haiku.jsonl.

Outputs, in data/<dataset>/results/<subset>/: stage10_judge[_tag].jsonl (every verdict),
stage10_judge[_tag].json (the summary), stage10_hand_labels[_tag].csv and .md (to label).
Labels come back as labels/<dataset>/stage10_hand_labels[_tag].csv in the repo.

Usage:
  python -m steadyrag.eval.judge miracl-en --subset subset-100k-sib10-seed0 [--answers-tag haiku]
"""

import argparse
import csv
import hashlib
import json
import random
import time
from pathlib import Path

from steadyrag import results
from steadyrag.answer import (MAX_TOKENS, PRICE_PER_MTOK, cost_usd, estimate_usd, load_records, output_paths,
                              send_all, tokens_in)
from steadyrag.datasets import REPO_ROOT, dataset_dir, load_manifest
from steadyrag.datasets.qrels import load_qrels
from steadyrag.datasets.topics import load_topics
from steadyrag.embed import read_passages
from steadyrag.eval.split import split_questions
from steadyrag.search.compare import N_TUNE

MODEL = "claude-haiku-5-5"
EFFORT = "medium"
MAX_USD = 5.0
EST_OUTPUT_TOKENS = 400
N_ORDINARY = 6
LABEL_FIELDS = ["answerable", "faithful", "citations_correct"]

SYSTEM = """You check replies written from numbered Wikipedia passages. You get a question, the passages, and either an answer that cites passages by number or a refusal.

1. answerable: true if the passages, taken together, contain enough to answer the question; false otherwise.
2. claims: for an answer, list each factual claim it makes, in its own words. For each claim:
   - supported: true if at least one passage states it or it follows directly from them;
   - cited_support: true if a passage the answer cites for that claim states it.
   For a refusal, return an empty list.

Judge only against the passages. A claim that is true in the world but not in the passages is not supported."""

SCHEMA = {
    "type": "object",
    "properties": {
        "answerable": {"type": "boolean"},
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"claim": {"type": "string"}, "supported": {"type": "boolean"},
                               "cited_support": {"type": "boolean"}},
                "required": ["claim", "supported", "cited_support"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["answerable", "claims"],
    "additionalProperties": False,
}


def judge_message(record: dict, passages: list[dict]) -> str:
    blocks = "\n\n".join(f"[{i}] {p['title']}\n{p['text']}" for i, p in enumerate(passages, 1))
    if record["refused"]:
        reply = f"Refusal: {record['answer']}"
    else:
        reply = f"Answer: {record['answer']}\nCited passages: {', '.join(map(str, record['citations'])) or 'none'}"
    return f"Question: {record['question']}\n\nPassages:\n\n{blocks}\n\n{reply}"


def request(record: dict, passages: list[dict], model: str = MODEL) -> dict:
    return {
        "model": model,
        "max_tokens": MAX_TOKENS,
        "system": SYSTEM,
        "messages": [{"role": "user", "content": judge_message(record, passages)}],
        "output_config": {"effort": EFFORT, "format": {"type": "json_schema", "schema": SCHEMA}},
    }


def verdict(claims: list[dict]) -> dict:
    return {
        "faithful": all(c["supported"] for c in claims) if claims else None,
        "citations_correct": all(c["cited_support"] for c in claims) if claims else None,
        "unsupported_claims": sum(not c["supported"] for c in claims),
    }


def judge_one(client, record: dict, passages: list[dict], model: str = MODEL) -> dict:
    started = time.perf_counter()
    for _ in range(2):
        response = client.beta.messages.create(**request(record, passages, model))
        if response.stop_reason != "schema_enforcement_failed":
            break
    usage = response.usage
    out = {"judge_model": response.model, "stop_reason": response.stop_reason, "input_tokens": usage.input_tokens,
           "output_tokens": usage.output_tokens, "cost_usd": round(cost_usd(model, usage.input_tokens, usage.output_tokens), 6),
           "latency_ms": round((time.perf_counter() - started) * 1000)}
    text = next((b.text for b in reversed(response.content) if b.type == "text"), "")
    try:
        data = json.loads(text) if response.stop_reason == "end_turn" else None
    except json.JSONDecodeError:
        data = None
    if data is None:
        return {**out, "error": f"stop_reason {response.stop_reason}" if response.stop_reason != "end_turn" else "reply is not JSON"}
    return {**out, "answerable": data["answerable"], "claims": data["claims"], **verdict(data["claims"])}


def key(record: dict) -> str:
    return f"{record['condition']}|{record['question_id']}"


def has_evidence(record: dict, qrels: dict) -> bool:
    relevant = {d for d, label in qrels[record["question_id"]].items() if label > 0}
    return bool(relevant & set(record["passage_ids"]))


def share(flags) -> float | None:
    flags = [f for f in flags if f is not None]
    return round(sum(flags) / len(flags), 4) if flags else None


def summarise(verdicts: list[dict], answers: dict[str, dict], qrels: dict, tune: set, heldout: set) -> list[dict]:
    rows = []
    for condition in ["retrieved", "evidence removed"]:
        for split_name, ids in [("tune", tune), ("heldout", heldout)]:
            group = [v for v in verdicts if v["key"].startswith(condition + "|") and v["question_id"] in ids]
            if not group:
                continue
            ok = [v for v in group if "error" not in v]
            answered = [v for v in ok if not answers[v["key"]]["refused"]]
            refused = [v for v in ok if answers[v["key"]]["refused"]]
            no_evidence = [v for v in answered if not has_evidence(answers[v["key"]], qrels)]
            rows.append({
                "condition": condition, "split": split_name, "judged": len(group), "errors": len(group) - len(ok),
                "answers": len(answered),
                "faithful": share(v["faithful"] for v in answered),
                "citations correct": share(v["citations_correct"] for v in answered),
                "mean claims": round(sum(len(v["claims"]) for v in answered) / len(answered), 2) if answered else None,
                "refusals": len(refused),
                "refusals judged answerable": share(v["answerable"] for v in refused),
                "answers with no relevant passage in the top 5": len(no_evidence),
                "of those, faithful": share(v["faithful"] for v in no_evidence),
                "cost_usd": round(sum(v["cost_usd"] for v in group), 4),
            })
    return rows


def label_groups(answers: list[dict], qrels: dict, heldout: set, seed: int = 0) -> list[tuple[str, dict]]:
    retrieved = [r for r in answers if r["condition"] == "retrieved" and "error" not in r]
    refused = [r for r in retrieved if r["refused"] and r["question_id"] in heldout and has_evidence(r, qrels)]
    no_evidence = [r for r in retrieved if not r["refused"] and not has_evidence(r, qrels)]
    ordinary = [r for r in retrieved if not r["refused"] and r["question_id"] in heldout and has_evidence(r, qrels)]
    ordinary = random.Random(seed).sample(ordinary, min(N_ORDINARY, len(ordinary)))
    return ([("refused, relevant passage in top 5", r) for r in refused]
            + [("answered, no relevant passage in top 5", r) for r in no_evidence]
            + [("answered, relevant passage in top 5", r) for r in ordinary])


def export_labels(groups, passages: dict[str, dict], out_dir: Path, tag: str = "") -> tuple[Path, Path]:
    stem = f"stage10_hand_labels_{tag}" if tag else "stage10_hand_labels"
    csv_path, md_path = out_dir / f"{stem}.csv", out_dir / f"{stem}.md"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["key", "group", "question", "reply", "refused", "citations"] + [f"human_{x}" for x in LABEL_FIELDS] + ["notes"])
        for group, r in groups:
            writer.writerow([key(r), group, r["question"], r["answer"], r["refused"], " ".join(map(str, r["citations"]))]
                            + [""] * (len(LABEL_FIELDS) + 1))
    lines = ["# Stage 10 hand labels", "",
             "For each reply, fill the CSV's columns with y or n (leave blank if unsure):",
             "- human_answerable: do the five passages hold enough to answer the question?",
             "- human_faithful: is every claim in the answer stated in the passages? (blank for refusals)",
             "- human_citations_correct: does each claim cite a passage that states it? (blank for refusals)",
             "", f"Save the filled file as labels/<dataset>/{stem}.csv in the repo.", ""]
    for n, (group, r) in enumerate(groups, 1):
        lines += [f"## {n}. {r['question']}", "", f"`{key(r)}` · {group}", ""]
        for i, d in enumerate(r["passage_ids"], 1):
            p = passages[d]
            lines += [f"**[{i}] {p['title']}** ({d}): {p['text']}", ""]
        lines += [f"**{'Refusal' if r['refused'] else 'Answer'}:** {r['answer']}",
                  f"Citations: {r['citations'] or 'none'}", ""]
    md_path.write_text("\n".join(lines) + "\n")
    return csv_path, md_path


def read_labels(path: Path) -> dict[str, dict]:
    """{key: {field: True/False}} for the rows a person filled."""
    if not path.exists():
        return {}
    out = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            labels = {}
            for field in LABEL_FIELDS:
                value = (row.get(f"human_{field}") or "").strip().lower()
                if value in {"y", "yes", "1", "true"}:
                    labels[field] = True
                elif value in {"n", "no", "0", "false"}:
                    labels[field] = False
            if labels:
                out[row["key"]] = labels
    return out


def agreement(labels: dict[str, dict], verdicts: dict[str, dict]) -> dict:
    from sklearn.metrics import cohen_kappa_score

    out = {}
    for field in LABEL_FIELDS:
        pairs = [(labels[k][field], verdicts[k][field]) for k in labels
                 if field in labels[k] and k in verdicts and verdicts[k].get(field) is not None]
        if not pairs:
            out[field] = {"labelled": 0}
            continue
        human, judge = zip(*pairs)
        agree = sum(h == j for h, j in pairs)
        kappa = cohen_kappa_score(human, judge) if len(set(human) | set(judge)) > 1 else None
        out[field] = {"labelled": len(pairs), "agreement": round(agree / len(pairs), 4),
                      "kappa": None if kappa is None else round(float(kappa), 4),
                      "human yes": sum(human), "judge yes": sum(judge),
                      "disagreements": [k for k in labels if field in labels[k] and k in verdicts
                                        and verdicts[k].get(field) is not None and labels[k][field] != verdicts[k][field]]}
    return out


def run_judge(dataset: str, subset: str, client=None, answers_tag: str = "", model: str = MODEL,
              max_usd: float = MAX_USD, force: bool = False, labels_path: Path | None = None) -> dict:
    base = dataset_dir(dataset)
    manifest = load_manifest(dataset)
    out_dir = base / "results" / subset
    _, answers_log = output_paths(out_dir, "stage8_answers", answers_tag)
    answers_list = [json.loads(line) for line in answers_log.read_text().splitlines() if line]
    answers = {key(r): r for r in answers_list if "error" not in r}
    # Stage 8 records never change once written, so a verdict is keyed by its reply and
    # stays valid when stage 8 adds replies; only the judge's own settings make the config.
    inputs = {"judge_model": model, "effort": EFFORT, "system": SYSTEM, "schema": SCHEMA, "answers": answers_log.name}
    config = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()[:16]
    out, log = output_paths(out_dir, "stage10_judge", answers_tag)
    labels_path = labels_path or REPO_ROOT / "labels" / dataset / (f"stage10_hand_labels_{answers_tag}.csv" if answers_tag else "stage10_hand_labels.csv")

    qrels = load_qrels(base / manifest["files"]["qrels-dev"]["path"])
    topics = load_topics(base / manifest["files"]["topics-dev"]["path"])
    tune, heldout = split_questions(list(topics), N_TUNE)
    passages = {p["docid"]: p for p in read_passages(base / "processed" / subset / "passages.jsonl")}

    if force:
        log.unlink(missing_ok=True)
    verdicts = load_records(log, config)
    done = {v["key"] for v in verdicts}
    todo = [k for k in answers if k not in done]
    if todo:
        input_tokens = sum(tokens_in(SYSTEM + judge_message(answers[k], [passages[d] for d in answers[k]["passage_ids"]]))
                           for k in todo)
        print(f"{len(todo)} judge calls to {model}: estimated ${estimate_usd(model, input_tokens, EST_OUTPUT_TOKENS * len(todo))}"
              f" (stops at ${max_usd})", flush=True)
        if client is None:
            import anthropic

            client = anthropic.Anthropic()

        def work(k):
            r = answers[k]
            return {"config": config, "key": k, "question_id": r["question_id"],
                    **judge_one(client, r, [passages[d] for d in r["passage_ids"]], model)}

        send_all(todo, work, log, verdicts, max_usd)

    by_key = {v["key"]: v for v in verdicts if "error" not in v}
    groups = label_groups(answers_list, qrels, set(heldout))
    export_labels(groups, passages, out_dir, answers_tag)
    labels = read_labels(labels_path)
    result = results.save(out, inputs, {
        "dataset": dataset, "subset": subset, "answers": answers_log.name, "answers_sha256": hashlib.sha256(answers_log.read_bytes()).hexdigest(),
        "judge_model": model,
        "complete": set(answers) <= {v["key"] for v in verdicts}, "verdicts": len(verdicts),
        "cost_usd": round(sum(v["cost_usd"] for v in verdicts), 4),
        "rows": summarise(verdicts, answers, qrels, set(tune), set(heldout)),
        "label_set": {g: sum(1 for x, _ in groups if x == g) for g, _ in groups},
        "agreement": agreement(labels, by_key) if labels else None,
        "labels_file": str(labels_path) if labels else None,
    })
    return {**result, "path": str(out), "log": str(log)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset")
    parser.add_argument("--subset", required=True)
    parser.add_argument("--answers-tag", default="", help="judge stage8_answers_<tag>.jsonl")
    parser.add_argument("--model", default=MODEL, choices=sorted(PRICE_PER_MTOK))
    parser.add_argument("--max-usd", type=float, default=MAX_USD)
    parser.add_argument("--labels", type=Path, help="filled hand labels (default labels/<dataset>/stage10_hand_labels.csv)")
    parser.add_argument("--force", action="store_true", help="discard saved verdicts and judge again")
    args = parser.parse_args()
    result = run_judge(args.dataset, args.subset, answers_tag=args.answers_tag, model=args.model,
                       max_usd=args.max_usd, force=args.force, labels_path=args.labels)
    print(f"judge: {result['judge_model']} | answers: {result['answers']} | verdicts: {result['verdicts']} | "
          f"complete: {result['complete']} | cost: ${result['cost_usd']}")
    for row in result["rows"]:
        print(json.dumps(row))
    print("label set:", result["label_set"])
    print("agreement with hand labels:", json.dumps(result["agreement"], indent=2) if result["agreement"] else "no labels yet")
    print(f"wrote {result['path']} and {result['log']}")


if __name__ == "__main__":
    main()

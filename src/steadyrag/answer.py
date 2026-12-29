"""Stage 8: cited answers from the reranked top 5, and refusals when the evidence is missing.

Each question gets the top K (5) passages of the best stage 7 reranked list (the one with
the highest tuning nDCG@10) and one call to Claude. The reply is JSON, enforced by the API:
{"refused": bool, "answer": str, "citations": [passage numbers]}.

Two conditions:
- "retrieved": every question with its own top 5;
- "evidence removed": N_EVIDENCE_REMOVED held-out questions, each given another question's
  top 5. The right reply is a refusal, so this measures refusing when evidence is missing.

Recorded per reply: the answer, citations, whether it refused, the model that answered,
tokens, cost and latency. Summarised per condition and split: refusal rate, citations that
point at a passage given, answers citing a passage MIRACL judged relevant, answers given
when no relevant passage was in the top 5, latency and cost. Whether each answer is true
to its passages is stage 10's job (an LLM judge, checked by hand).

Decisions:
- claude-haiku-5-5 by default (--model picks another priced model), at effort medium.
  Thinking counts in the output tokens.
- Server-side fallbacks ("default") for the models that offer them (not Haiku): if a
  safety classifier declines, the API reruns the request on a fallback model in the same
  call, and the record names the model that answered.
- Passages first, question last, each passage as "[n] title" then its text. Answers must
  use only the passages; the prompt asks for a refusal rather than an answer from memory.
- Citations are not limited to 1..K by the schema; a number outside that range counts as
  an invalid citation.
- Calls run WORKERS at a time; the SDK retries rate limits and server errors.
- Every reply is appended to stage8_answers.jsonl as it arrives. A rerun with the same
  settings sends only the questions without a reply, so a crash costs nothing twice.
  Replies made with other settings are never dropped silently: the run stops and asks
  for --tag (another pair of files, e.g. stage8_answers_haiku.json) or --force.
- The estimated cost is printed before anything is sent, and max_usd stops sending new
  requests once the replies so far cost that much.

Outputs, in data/<dataset>/results/<subset>/: stage8_answers[_tag].jsonl (every reply)
and stage8_answers[_tag].json (the summary).

Needs ANTHROPIC_API_KEY (or another credential the SDK finds) and the `answer` extra:
  pip install -e ".[answer]"
  python -m steadyrag.answer miracl-en --subset subset-100k-sib10-seed0 [--model claude-opus-5-6] [--tag opus] [--limit 5]
"""

import argparse
import hashlib
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

from steadyrag import results
from steadyrag.datasets import dataset_dir, load_manifest
from steadyrag.datasets.qrels import load_qrels
from steadyrag.datasets.topics import load_topics
from steadyrag.embed import read_passages
from steadyrag.eval.split import split_questions
from steadyrag.search.compare import N_TUNE

MODEL = "claude-haiku-5-5"
EFFORT = "medium"
MAX_TOKENS = 4000
K = 5
N_EVIDENCE_REMOVED = 100
WORKERS = 8
MAX_USD = 30.0
EST_OUTPUT_TOKENS = 500  # per reply, thinking included, for the estimate printed before a run
# $ per million input and output tokens; a reply served by a fallback model is priced as the model asked.
PRICE_PER_MTOK = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-6": (2.0, 10.0), "claude-opus-5-6": (4.0, 20.0)}
WITH_FALLBACKS = {"claude-sonnet-5-6", "claude-opus-5-6"}
CONDITIONS = ["retrieved", "evidence removed"]

SYSTEM = """You answer questions using only the numbered Wikipedia passages in the user's message.

- If the passages contain the answer, write it in one to three sentences. Cite each passage you used by its number in square brackets, like [2], and list those numbers in "citations".
- If the passages do not contain enough to answer, set "refused" to true, say in one sentence what is missing, and leave "citations" empty. Do not answer from your own knowledge, even if you know the answer.
- Use no facts that are not in the passages."""

SCHEMA = {
    "type": "object",
    "properties": {
        "refused": {"type": "boolean"},
        "answer": {"type": "string"},
        "citations": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["refused", "answer", "citations"],
    "additionalProperties": False,
}


def user_message(question: str, passages: list[dict]) -> str:
    blocks = [f"[{i}] {p['title']}\n{p['text']}" for i, p in enumerate(passages, 1)]
    return "Passages:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


def request(question: str, passages: list[dict], model: str = MODEL) -> dict:
    req = {
        "model": model,
        "max_tokens": MAX_TOKENS,
        "system": SYSTEM,
        "messages": [{"role": "user", "content": user_message(question, passages)}],
        "output_config": {"effort": EFFORT, "format": {"type": "json_schema", "schema": SCHEMA}},
    }
    if model in WITH_FALLBACKS:
        req.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")
    return req


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    price_in, price_out = PRICE_PER_MTOK[model]
    return (input_tokens * price_in + output_tokens * price_out) / 1e6


def parse(response, model: str = MODEL) -> dict:
    """The reply's fields, or an error naming why there is no usable JSON."""
    usage = response.usage
    out = {
        "stop_reason": response.stop_reason,
        "model": response.model,
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "cost_usd": round(cost_usd(model, usage.input_tokens, usage.output_tokens), 6),
    }
    if response.stop_reason != "end_turn":
        return {**out, "error": f"stop_reason {response.stop_reason}"}
    text = next((b.text for b in reversed(response.content) if b.type == "text"), "")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return {**out, "error": "reply is not JSON"}
    return {**out, "refused": data["refused"], "answer": data["answer"], "citations": data["citations"]}


def ask(client, question: str, passages: list[dict], model: str = MODEL) -> dict:
    """One call, timed. A reply that failed the schema is discarded and asked once more."""
    started = time.perf_counter()
    for _ in range(2):
        reply = parse(client.beta.messages.create(**request(question, passages, model)), model)
        if reply["stop_reason"] != "schema_enforcement_failed":
            break
    return {**reply, "latency_ms": round((time.perf_counter() - started) * 1000)}


def choose_run(stage7_rows: list[dict]) -> str:
    """The reranked list with the highest tuning nDCG@10."""
    reranked = [r for r in stage7_rows if r["method"].endswith("+ rerank")]
    return max(reranked, key=lambda r: r["tune ndcg@10"])["method"]


def evidence_removed_pairs(question_ids: list[str], seed: int = 0) -> dict[str, str]:
    """Pair each question with another one from the list, never itself."""
    shuffled = list(question_ids)
    random.Random(seed).shuffle(shuffled)
    return {q: shuffled[(i + 1) % len(shuffled)] for i, q in enumerate(shuffled)}


def valid_citations(record: dict) -> bool:
    return bool(record["citations"]) and all(1 <= c <= len(record["passage_ids"]) for c in record["citations"])


def cited_ids(record: dict) -> set[str]:
    return {record["passage_ids"][c - 1] for c in record["citations"] if 1 <= c <= len(record["passage_ids"])}


def share(flags: list[bool]) -> float | None:
    return round(sum(flags) / len(flags), 4) if flags else None


def summarise(records: list[dict], qrels: dict, tune: list[str], heldout: list[str], model: str = MODEL) -> list[dict]:
    def relevant(r):
        return {d for d, label in qrels[r["question_id"]].items() if label > 0}

    def evidence(r):
        return bool(relevant(r) & set(r["passage_ids"]))

    rows = []
    for condition in CONDITIONS:
        for split_name, ids in [("tune", set(tune)), ("heldout", set(heldout))]:
            group = [r for r in records if r["condition"] == condition and r["question_id"] in ids]
            if not group:
                continue
            ok = [r for r in group if "error" not in r]
            answered = [r for r in ok if not r["refused"]]
            latencies = np.array([r["latency_ms"] for r in group]) / 1000
            rows.append({
                "condition": condition,
                "split": split_name,
                "questions": len(group),
                "errors": len(group) - len(ok),
                "refused": share([r["refused"] for r in ok]),
                "answered with a relevant passage in the top 5": sum(evidence(r) for r in answered),
                "answered with no relevant passage in the top 5": sum(not evidence(r) for r in answered),
                "refused with a relevant passage in the top 5": sum(evidence(r) for r in ok if r["refused"]),
                "answers with valid citations": share([valid_citations(r) for r in answered]),
                "answers citing a relevant passage": share([bool(cited_ids(r) & relevant(r)) for r in answered]),
                "p50_s": round(float(np.percentile(latencies, 50)), 2),
                "p95_s": round(float(np.percentile(latencies, 95)), 2),
                "mean_output_tokens": round(float(np.mean([r["output_tokens"] for r in ok])), 1) if ok else None,
                "cost_usd": round(sum(r["cost_usd"] for r in group), 4),
                "served_by_fallback": sum(r["model"] != model for r in group),
            })
    return rows


def load_records(path, config: str, force: bool = False) -> list[dict]:
    """The saved records made with this config. Records made with another one stop the run unless force."""
    if not path.exists():
        return []
    records = [json.loads(line) for line in path.read_text().splitlines() if line]
    mine = [r for r in records if r["config"] == config]
    if len(mine) < len(records) and not force:
        raise ValueError(f"{path} holds {len(records) - len(mine)} records made with other settings. "
                         "Pass a tag to write separate files, or --force to discard them.")
    return mine


def estimate_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    return round(cost_usd(model, input_tokens, output_tokens), 2)


def tokens_in(text: str) -> int:
    """A rough count for estimates: about 4 characters per token in English."""
    return len(text) // 4 + 1


def send_all(todo: list, work, log, records: list[dict], max_usd: float, workers: int = WORKERS) -> None:
    """Run work(job) for each job, `workers` at a time, appending each record to `log` (and to
    `records`) as it arrives. Once the records cost max_usd, jobs not yet started are skipped."""
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("".join(json.dumps(r) + "\n" for r in records))
    spent = [sum(r["cost_usd"] for r in records)]

    def guarded(job):
        if spent[0] >= max_usd:  # read by worker threads; only the loop below adds to it
            return None
        return work(job)

    with ThreadPoolExecutor(workers) as pool, open(log, "a") as f:
        futures = [pool.submit(guarded, j) for j in todo]
        for n, future in enumerate(as_completed(futures), 1):
            if (record := future.result()) is None:
                continue
            f.write(json.dumps(record) + "\n")
            f.flush()
            records.append(record)
            spent[0] += record["cost_usd"]
            if n % 50 == 0 or n == len(todo):
                print(f"{n}/{len(todo)} replies, ${spent[0]:.2f} so far", flush=True)


def output_paths(out_dir, name: str, tag: str = ""):
    stem = f"{name}_{tag}" if tag else name
    return out_dir / f"{stem}.json", out_dir / f"{stem}.jsonl"


def run_answers(dataset: str, subset: str, client=None, model: str = MODEL, limit: int | None = None,
                max_usd: float = MAX_USD, force: bool = False, tag: str = "") -> dict:
    if model not in PRICE_PER_MTOK:
        raise ValueError(f"no price for {model}; add it to PRICE_PER_MTOK")
    manifest = load_manifest(dataset)
    base = dataset_dir(dataset)
    out_dir = base / "results" / subset
    stage7 = json.loads((out_dir / "stage7_rerank.json").read_text())
    runs_path = out_dir / "stage7_reranked_runs.json"
    run_name = choose_run(stage7["rows"])
    inputs = {
        "model": model, "effort": EFFORT, "max_tokens": MAX_TOKENS, "k": K, "system": SYSTEM, "schema": SCHEMA,
        "fallbacks": "default" if model in WITH_FALLBACKS else None, "n_evidence_removed": N_EVIDENCE_REMOVED, "n_tune": N_TUNE, "limit": limit,
        "retrieval": run_name, "reranked_runs_sha256": hashlib.sha256(runs_path.read_bytes()).hexdigest(),
    }
    config = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()[:16]
    out, log = output_paths(out_dir, "stage8_answers", tag)

    qrels = load_qrels(base / manifest["files"]["qrels-dev"]["path"])
    topics = load_topics(base / manifest["files"]["topics-dev"]["path"])
    tune, heldout = split_questions(list(topics), N_TUNE)
    run = json.loads(runs_path.read_text())["runs"][run_name]
    passages = {p["docid"]: p for p in read_passages(base / "processed" / subset / "passages.jsonl")}

    questions = (tune[:limit] + heldout[:limit]) if limit else tune + heldout
    removed = evidence_removed_pairs(heldout[: min(N_EVIDENCE_REMOVED, limit or N_EVIDENCE_REMOVED)])
    jobs = [("retrieved", q, run[q][:K]) for q in questions]
    jobs += [("evidence removed", q, run[other][:K]) for q, other in removed.items()]

    if force:
        log.unlink(missing_ok=True)
    records = load_records(log, config)
    done = {(r["condition"], r["question_id"]) for r in records}
    todo = [j for j in jobs if (j[0], j[1]) not in done]
    if not todo and (saved := results.load_if_fresh(out, inputs)):
        return {**saved, "skipped": True, "path": str(out), "log": str(log)}

    if todo:
        input_tokens = sum(tokens_in(SYSTEM + user_message(topics[q], [passages[d] for d in pids])) for _, q, pids in todo)
        print(f"{len(todo)} calls to {model}: estimated ${estimate_usd(model, input_tokens, EST_OUTPUT_TOKENS * len(todo))}"
              f" (stops at ${max_usd})", flush=True)
        if client is None:
            import anthropic

            client = anthropic.Anthropic()

        def work(job):
            condition, q, pids = job
            return {"config": config, "condition": condition, "question_id": q, "question": topics[q],
                    "passage_ids": pids, **ask(client, topics[q], [passages[d] for d in pids], model)}

        send_all(todo, work, log, records, max_usd)

    jobs_done = {(r["condition"], r["question_id"]) for r in records}
    result = results.save(out, inputs, {
        "dataset": dataset,
        "subset": subset,
        "retrieval": run_name,
        "complete": all((j[0], j[1]) in jobs_done for j in jobs),
        "replies": len(records),
        "cost_usd": round(sum(r["cost_usd"] for r in records), 4),
        "model": model,
        "rows": summarise(records, qrels, tune, heldout, model),
    })
    return {**result, "skipped": False, "path": str(out), "log": str(log)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset")
    parser.add_argument("--subset", required=True)
    parser.add_argument("--limit", type=int, default=None, help="first N tuning and N held-out questions only")
    parser.add_argument("--model", default=MODEL, choices=sorted(PRICE_PER_MTOK))
    parser.add_argument("--max-usd", type=float, default=MAX_USD, help="stop sending once replies cost this much")
    parser.add_argument("--tag", default="", help="write stage8_answers_<tag>.json(l), keeping other runs' files")
    parser.add_argument("--force", action="store_true", help="discard saved replies and ask again")
    args = parser.parse_args()
    result = run_answers(args.dataset, args.subset, model=args.model, limit=args.limit, max_usd=args.max_usd,
                         force=args.force, tag=args.tag)
    if result["skipped"]:
        print("saved replies match these settings; nothing sent (use --force)")
    print(f"model: {result['inputs']['model']} | retrieval: {result['retrieval']} top {K} | replies: {result['replies']} | "
          f"complete: {result['complete']} | cost: ${result['cost_usd']}")
    for row in result["rows"]:
        print(json.dumps(row))
    print(f"wrote {result['path']} and {result['log']}")


if __name__ == "__main__":
    main()

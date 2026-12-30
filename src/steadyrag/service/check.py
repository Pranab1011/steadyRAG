"""Stage 9: check the running API against the offline pipeline, and try the chat.

1. Retrieval: every held-out question through POST /search (k = 50, no Claude, free).
   The served list is scored like stage 7 (recall@5, recall@50, nDCG@10) and compared with
   stage 7's best row, hybrid RRF + rerank with exact search. The only intended
   difference is Qdrant HNSW in place of exact search, so the numbers should be close;
   top-5 agreement with stage 7's saved lists says how close.
2. Chat (needs Claude on the server): N_CHAT held-out questions, one turn each, then
   FOLLOW_UPS, two-turn conversations whose second message only makes sense with the
   first. Their rewritten questions are saved for reading.

Timings per step come from the server (its timings_ms) and the client (whole request,
time to first token). Requests rotate through the dummy users so no one hits the rate
limit. Questions go one at a time: this measures a quiet server; stage 12 adds load.

Output: data/<dataset>/results/<subset>/stage9_api.json (or --name), reused while its inputs (index
version, model, settings below) are unchanged.

Usage:
  python -m steadyrag.service.check miracl-en --subset subset-100k-sib10-seed0 \\
      --base-url http://127.0.0.1:8000 --users data/keys/users.json [--chat]
"""

import argparse
from collections import Counter
import asyncio
import json
from pathlib import Path

import httpx

from steadyrag import results
from steadyrag.datasets import dataset_dir, load_manifest
from steadyrag.datasets.qrels import load_qrels
from steadyrag.datasets.topics import load_topics
from steadyrag.eval.retrieval import evaluate_run
from steadyrag.eval.split import split_questions
from steadyrag.search.compare import N_TUNE
from steadyrag.service.client import chat_once, load_users, percentiles, proxy_headers, search_once

METRICS = ["recall@5", "recall@50", "ndcg@10"]
STAGE7_ROW = "hybrid rrf (bm25 + bge-m3) + rerank"
N_CHAT = 20
FOLLOW_UPS = [
    ("Who wrote Pride and Prejudice?", "When was she born?"),
    ("What is the capital of Iceland?", "How many people live there?"),
    ("Who painted the Mona Lisa?", "Where is it kept today?"),
    ("When did the Second World War end?", "Which countries were on the winning side?"),
    ("What is the largest planet in the Solar System?", "How many moons does it have?"),
]
STEPS = ["rewrite", "embed", "search", "bm25", "fuse", "rerank", "llm_first_token", "llm", "total"]


async def run_searches(base_url, users, questions: dict[str, str]) -> tuple[dict, list[dict]]:
    run, replies = {}, []
    async with httpx.AsyncClient(headers=proxy_headers(), timeout=120) as client:
        for n, (q, text) in enumerate(questions.items()):
            reply = await search_once(client, base_url, users[n % len(users)], text, use_cache=False, k=50)
            reply["question_id"] = q
            replies.append(reply)
            run[q] = [p["docid"] for p in reply.get("passages", [])]
    return run, replies


async def run_chats(base_url, users, questions: list[str]) -> tuple[list[dict], list[dict]]:
    singles, conversations = [], []
    async with httpx.AsyncClient(headers=proxy_headers(), timeout=300) as client:
        for n, text in enumerate(questions):
            singles.append(await chat_once(client, base_url, users[n % len(users)], f"check-{n}", text, use_cache=False))
        for n, (first, second) in enumerate(FOLLOW_UPS):
            user, session = users[n % len(users)], f"follow-up-{n}"
            turns = [await chat_once(client, base_url, user, session, m, use_cache=False) for m in (first, second)]
            conversations.append({"turns": [{"message": t["message"], "question": t.get("done", {}).get("question"),
                                             "answer": t.get("done", {}).get("answer"),
                                             "refused": t.get("done", {}).get("refused"), "error": t["error"]}
                                            for t in turns]})
            singles.extend(turns)
    return singles, conversations


def step_table(timings: list[dict]) -> dict:
    return {s: percentiles([t.get(s) for t in timings], (50, 95)) for s in STEPS if any(s in t for t in timings)}


def run_check(dataset: str, subset: str, base_url: str, users_path: Path, chat: bool, force: bool = False,
              name: str = "stage9_api") -> dict:
    base = dataset_dir(dataset)
    manifest = load_manifest(dataset)
    out_dir = base / "results" / subset
    out = out_dir / f"{name}.json"
    health = httpx.get(f"{base_url}/health", headers=proxy_headers(), timeout=30).json()
    inputs = {"index_version": health["index_version"], "model": health["model"], "metrics": METRICS, "k": 50,
              "chat": chat, "n_chat": N_CHAT, "follow_ups": FOLLOW_UPS, "n_tune": N_TUNE}
    if not force and (saved := results.load_if_fresh(out, inputs)):
        return {**saved, "skipped": True, "path": str(out)}

    users = load_users(users_path)
    qrels = load_qrels(base / manifest["files"]["qrels-dev"]["path"])
    topics = load_topics(base / manifest["files"]["topics-dev"]["path"])
    _, heldout = split_questions(list(topics), N_TUNE)

    served, replies = asyncio.run(run_searches(base_url, users, {q: topics[q] for q in heldout}))
    errors = [r for r in replies if r["status"] != "ok"]
    if len(errors) == len(replies):
        raise RuntimeError(f"every /search request failed; the first: {errors[0]['error']}")
    scores = evaluate_run(served, {q: qrels[q] for q in heldout}, METRICS)
    stage7 = json.loads((out_dir / "stage7_rerank.json").read_text())
    offline_row = next(r for r in stage7["rows"] if r["method"] == STAGE7_ROW)
    offline_run = json.loads((out_dir / "stage7_reranked_runs.json").read_text())["runs"][STAGE7_ROW]
    same_top5 = [len(set(served[q][:5]) & set(offline_run[q][:5])) / 5 for q in heldout if served[q]]
    retrieval = {
        "questions": len(heldout),
        "errors": len(errors),
        "served": {m: round(v, 4) for m, v in scores.items()},
        "stage7_exact": {m: offline_row[f"heldout {m}"] for m in METRICS},
        "top5_overlap_with_stage7": round(sum(same_top5) / len(same_top5), 4) if same_top5 else None,
        "server_ms": step_table([r["timings_ms"] for r in replies if r["status"] == "ok"]),
        "client_total_s": percentiles([r["total_s"] for r in replies if r["status"] == "ok"], (50, 95)),
        "embedded_by": dict(Counter(r.get("embedded_by") for r in replies if r["status"] == "ok")),
        "error_examples": [r["error"] for r in errors[:5]],
    }

    chat_result = None
    if chat:
        singles, conversations = asyncio.run(run_chats(base_url, users, [topics[q] for q in heldout[:N_CHAT]]))
        ok = [s for s in singles if s["status"] == "ok"]
        chat_result = {
            "requests": len(singles),
            "errors": len(singles) - len(ok),
            "refused": sum(s["done"]["refused"] for s in ok),
            "answered_without_citations": sum(not s["done"]["refused"] and not s["done"]["citations"] for s in ok),
            "server_ms": step_table([s["done"]["timings_ms"] for s in ok]),
            "client_ttft_s": percentiles([s["ttft_s"] for s in ok], (50, 95)),
            "client_total_s": percentiles([s["total_s"] for s in ok], (50, 95)),
            "cost_usd": round(sum(s["done"]["cost_usd"] for s in ok), 4),
            "mean_tokens": {k: round(sum(s["done"]["tokens"][k] for s in ok) / len(ok), 1) for k in ("input", "output")} if ok else None,
            "conversations": conversations,
            "examples": [{"question": s["message"], "answer": s["done"]["answer"], "refused": s["done"]["refused"],
                          "citations": s["done"]["citations"]} for s in ok[:5]],
            "error_examples": [s["error"] for s in singles if s["status"] != "ok"][:5],
        }
    result = results.save(out, inputs, {"base_url": base_url, "health": health, "retrieval": retrieval, "chat": chat_result})
    return {**result, "skipped": False, "path": str(out)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset")
    parser.add_argument("--subset", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--users", type=Path, required=True, help="users.json from steadyrag.service.keys")
    parser.add_argument("--chat", action="store_true", help=f"also send {N_CHAT} questions and the follow-ups to /chat")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--name", default="stage9_api", help="result file name, e.g. stage13_outage_api for a bge-m3 outage")
    args = parser.parse_args()
    result = run_check(args.dataset, args.subset, args.base_url, args.users, args.chat, args.force, args.name)
    if result["skipped"]:
        print("saved result matches this index, model and settings; not rerun (use --force)")
    print(json.dumps({k: result[k] for k in ("retrieval", "chat")}, indent=2))
    print(f"wrote {result['path']}")


if __name__ == "__main__":
    main()

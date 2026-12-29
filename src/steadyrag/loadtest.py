"""Stage 12: load-test /chat with N concurrent dummy users, against any base URL.

For each level (default 1, 10, 16, 20 users) every user sends REQUESTS_PER_USER questions
one after another, each in a new session, as fast as answers come back (a closed loop:
one request in flight per user). Levels run one after another.

Per level: requests, errors and error rate (by kind: HTTP status, error event, client
error), throughput (successful answers per second of wall time), latency and time to
first token at p50/p95/p99, measured by the client, and the server's own step timings.

Decisions:
- Questions come from the MIRACL dev questions (or --questions, one per line, for the
  production stress test). Each request gets a question not used earlier in the run, so
  nothing is answered from the cache unless --use-cache is given and a question repeats.
- use_cache is false by default: the load test measures the full path (search, rerank,
  Claude), which is the worst case. --use-cache measures what users with repeated
  questions would see.
- The client does not retry: every failure counts.
- Each user's key comes from users.json (steadyrag.service.keys). Users beyond the file
  are refused.

Outputs: the summary JSON at --out, and every request as JSONL next to it.

Usage:
  python -m steadyrag.loadtest --base-url http://127.0.0.1:8000 --users data/keys/users.json \\
      --dataset miracl-en --levels 1,10,16,20 --requests-per-user 5 --out stage12_load.json
Cost on Claude Haiku: about 0.0004 USD per answered request.
"""

import argparse
import asyncio
import json
import time
from collections import Counter
from pathlib import Path

import httpx

from steadyrag.service.client import chat_once, load_users, percentiles, proxy_headers

LEVELS = [1, 10, 16, 20]
REQUESTS_PER_USER = 5
STEPS = ["rewrite", "embed", "search", "bm25", "fuse", "rerank", "llm_first_token", "llm", "total"]


def error_kind(reply: dict) -> str | None:
    if reply["status"] == "ok":
        return None
    if reply["http_status"] and reply["http_status"] != 200:
        return f"HTTP {reply['http_status']}"
    if reply["http_status"] == 200:
        return "error event"
    return "client: " + (reply["error"] or "").split(":")[0]


def summarise_level(users: int, replies: list[dict], wall_s: float) -> dict:
    ok = [r for r in replies if r["status"] == "ok"]
    kinds = Counter(k for r in replies if (k := error_kind(r)))
    server = [r["done"]["timings_ms"] for r in ok]
    return {
        "users": users,
        "requests": len(replies),
        "ok": len(ok),
        "errors": len(replies) - len(ok),
        "error_rate": round((len(replies) - len(ok)) / len(replies), 4) if replies else None,
        "error_kinds": dict(kinds),
        "wall_s": round(wall_s, 1),
        "throughput_rps": round(len(ok) / wall_s, 3) if wall_s else None,
        "latency_s": percentiles([r["total_s"] for r in ok]),
        "ttft_s": percentiles([r["ttft_s"] for r in ok]),
        "server_ms": {s: percentiles([t.get(s) for t in server], (50, 95)) for s in STEPS if any(s in t for t in server)},
        "cached": sum(r["done"]["cached"] for r in ok),
        "refused": sum(r["done"]["refused"] for r in ok),
        "cost_usd": round(sum(r["done"]["cost_usd"] for r in ok), 4),
        "error_examples": [r["error"] for r in replies if r["status"] != "ok"][:3],
    }


async def run_level(base_url: str, users: list[dict], questions: list[str], requests_per_user: int, use_cache: bool,
                    tag: str) -> tuple[list[dict], float]:
    async def one_user(n: int, user: dict) -> list[dict]:
        out = []
        for i in range(requests_per_user):
            question = questions[n * requests_per_user + i]
            reply = await chat_once(client, base_url, user, f"{tag}-u{n}-r{i}", question, use_cache)
            out.append({**reply, "level": len(users), "user_index": n})
        return out

    limits = httpx.Limits(max_connections=len(users) + 5, max_keepalive_connections=len(users) + 5)
    async with httpx.AsyncClient(headers=proxy_headers(), timeout=httpx.Timeout(300, connect=10), limits=limits) as client:
        started = time.perf_counter()
        per_user = await asyncio.gather(*(one_user(n, u) for n, u in enumerate(users)))
        wall = time.perf_counter() - started
    return [r for rs in per_user for r in rs], wall


def run(base_url: str, users: list[dict], questions: list[str], levels=LEVELS, requests_per_user=REQUESTS_PER_USER,
        use_cache: bool = False, tag: str = "load") -> tuple[list[dict], list[dict]]:
    if max(levels) > len(users):
        raise ValueError(f"{max(levels)} users wanted but the users file has {len(users)}")
    needed = sum(levels) * requests_per_user
    if needed > len(questions):
        raise ValueError(f"{needed} requests need {needed} distinct questions; only {len(questions)} given")
    rows, replies, offset = [], [], 0
    for level in levels:
        level_questions = questions[offset : offset + level * requests_per_user]
        offset += level * requests_per_user
        got, wall = asyncio.run(run_level(base_url, users[:level], level_questions, requests_per_user, use_cache,
                                          f"{tag}-{level}"))
        rows.append(summarise_level(level, got, wall))
        replies.extend(got)
        print(json.dumps({k: rows[-1][k] for k in ["users", "requests", "errors", "throughput_rps", "latency_s", "ttft_s"]}),
              flush=True)
    return rows, replies


def load_questions(dataset: str | None, path: Path | None) -> list[str]:
    if path:
        return [line.strip() for line in path.read_text().splitlines() if line.strip()]
    from steadyrag.datasets import dataset_dir, load_manifest
    from steadyrag.datasets.topics import load_topics
    from steadyrag.eval.split import split_questions
    from steadyrag.search.compare import N_TUNE

    topics = load_topics(dataset_dir(dataset) / load_manifest(dataset)["files"]["topics-dev"]["path"])
    tune, heldout = split_questions(list(topics), N_TUNE)
    return [topics[q] for q in heldout + tune]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--users", type=Path, required=True)
    parser.add_argument("--dataset", default="miracl-en", help="take questions from this dataset's dev topics")
    parser.add_argument("--questions", type=Path, help="or from this file, one question per line")
    parser.add_argument("--levels", default=",".join(map(str, LEVELS)))
    parser.add_argument("--requests-per-user", type=int, default=REQUESTS_PER_USER)
    parser.add_argument("--use-cache", action="store_true")
    parser.add_argument("--tag", default="load", help="prefix for session ids")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    levels = [int(x) for x in args.levels.split(",")]
    questions = load_questions(args.dataset, args.questions)
    health = httpx.get(f"{args.base_url}/health", headers=proxy_headers(), timeout=30).json()
    rows, replies = run(args.base_url, load_users(args.users), questions, levels, args.requests_per_user,
                        args.use_cache, args.tag)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    summary = {"base_url": args.base_url, "health": health, "levels": levels, "requests_per_user": args.requests_per_user,
               "use_cache": args.use_cache, "rows": rows, "cost_usd": round(sum(r["cost_usd"] for r in rows), 4)}
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    with open(args.out.with_suffix(".jsonl"), "w") as f:
        for r in replies:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {args.out} and {args.out.with_suffix('.jsonl')}")


if __name__ == "__main__":
    main()

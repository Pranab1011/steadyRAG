"""Stages 11 and 12: measure the cache, the rate limit, retries and the alias swap on a running API.

Subcommands, each writing one JSON file in data/<dataset>/results/<subset>/:

cache (stage11_cache.json): a workload of N_REQUESTS chat requests over N_QUESTIONS
  held-out questions, drawn with a seeded Zipf distribution (a few questions asked often,
  most rarely, as real traffic tends to be); a share of repeats is retyped (lowercase, no
  "?", extra spaces) to test normalisation. Run twice, one request at a time:
  cache off (use_cache=false) and cache on (after /admin/cache/clear). Reports the answer
  and embedding hit rates and latency and time to first token for each.
ratelimit (stage11_ratelimit.json): one user sends BURST /search requests at once; counts
  how many get 429 and checks Retry-After.
faults (stage11_faults.json): run against a server started with STEADYRAG_FAULTS
  (e.g. qdrant:0.3,llm:0.3). Sends FAULT_SEARCHES /search and FAULT_CHATS /chat requests;
  reports errors and the retries the server made (from its done events and traces).
swap (stage12_swap.json): while 4 users keep calling /search, runs reindex with a new
  tag, which builds a second collection and moves the alias. Reports errors during the
  run and which index versions answered.

Requests rotate through the dummy users so the rate limit stays out of the way, except
in `ratelimit`.

Usage:
  python -m steadyrag.service.bench cache miracl-en --subset S --base-url URL --users users.json --admin-key K
"""

import argparse
import asyncio
import json
import random
import threading
import time
from collections import Counter

import httpx
import numpy as np

from steadyrag.datasets import dataset_dir, load_manifest
from steadyrag.datasets.topics import load_topics
from steadyrag.eval.split import split_questions
from steadyrag.search.compare import N_TUNE
from steadyrag.service.cache import normalise
from steadyrag.service.client import chat_once, load_users, percentiles, proxy_headers, search_once

N_QUESTIONS = 40
N_REQUESTS = 150
ZIPF_S = 1.1
RETYPED_SHARE = 0.3
BURST = 40
FAULT_SEARCHES = 60
FAULT_CHATS = 10


def retype(question: str) -> str:
    return "  ".join(question.lower().rstrip("?").split(" "))


def zipf_workload(questions: list[str], n_requests: int, s: float = ZIPF_S, retyped: float = RETYPED_SHARE,
                  seed: int = 0) -> list[str]:
    rng = random.Random(seed)
    weights = [1 / (rank ** s) for rank in range(1, len(questions) + 1)]
    seen, out = set(), []
    for q in rng.choices(questions, weights=weights, k=n_requests):
        out.append(retype(q) if q in seen and rng.random() < retyped else q)
        seen.add(q)
    return out


def heldout_questions(dataset: str) -> list[str]:
    topics = load_topics(dataset_dir(dataset) / load_manifest(dataset)["files"]["topics-dev"]["path"])
    _, heldout = split_questions(list(topics), N_TUNE)
    return [topics[q] for q in heldout]


async def sequential_chats(base_url, users, messages, use_cache, tag) -> list[dict]:
    out = []
    async with httpx.AsyncClient(headers=proxy_headers(), timeout=300) as client:
        for n, message in enumerate(messages):
            out.append(await chat_once(client, base_url, users[n % len(users)], f"{tag}-{n}", message, use_cache))
    return out


def chat_summary(replies: list[dict]) -> dict:
    ok = [r for r in replies if r["status"] == "ok"]
    cached = [r for r in ok if r["done"]["cached"]]
    fresh = [r for r in ok if not r["done"]["cached"]]
    return {
        "requests": len(replies),
        "errors": len(replies) - len(ok),
        "answer_hits": len(cached),
        "answer_hit_rate": round(len(cached) / len(ok), 4) if ok else None,
        "latency_s": percentiles([r["total_s"] for r in ok], (50, 95)),
        "ttft_s": percentiles([r["ttft_s"] for r in ok], (50, 95)),
        "latency_s_hits": percentiles([r["total_s"] for r in cached], (50, 95)),
        "latency_s_misses": percentiles([r["total_s"] for r in fresh], (50, 95)),
        "mean_latency_s": round(float(np.mean([r["total_s"] for r in ok])), 3) if ok else None,
        "cost_usd": round(sum(r["done"]["cost_usd"] for r in ok), 4),
    }


def bench_cache(base_url, users, dataset, admin_key) -> dict:
    questions = heldout_questions(dataset)[:N_QUESTIONS]
    workload = zipf_workload(questions, N_REQUESTS)
    off = asyncio.run(sequential_chats(base_url, users, workload, False, "cache-off"))
    httpx.post(f"{base_url}/admin/cache/clear", headers={"X-Admin-Key": admin_key, **proxy_headers()}, timeout=30).raise_for_status()
    on = asyncio.run(sequential_chats(base_url, users, workload, True, "cache-on"))
    stats = httpx.get(f"{base_url}/health", headers=proxy_headers(), timeout=30).json()
    return {
        "workload": {"requests": N_REQUESTS, "distinct_questions": len({normalise(q) for q in workload}),
                     "retyped_requests": sum(q not in questions for q in workload), "zipf_s": ZIPF_S},
        "cache_off": chat_summary(off),
        "cache_on": chat_summary(on),
        "server_caches_after": {"answer": stats.get("answer_cache"), "embedding": stats.get("embedding_cache")},
    }


async def burst(base_url, user, n) -> list[dict]:
    async with httpx.AsyncClient(headers=proxy_headers(), timeout=60) as client:
        return await asyncio.gather(*(search_once(client, base_url, user, "Who wrote Pride and Prejudice?") for _ in range(n)))


def bench_ratelimit(base_url, users) -> dict:
    replies = asyncio.run(burst(base_url, users[-1], BURST))
    codes = Counter(r["http_status"] for r in replies)
    return {"user": users[-1]["user_id"], "burst": BURST, "status_codes": {str(k): v for k, v in codes.items()}}


async def mixed(base_url, users, questions, n_chats) -> tuple[list[dict], list[dict]]:
    searches, chats = [], []
    async with httpx.AsyncClient(headers=proxy_headers(), timeout=300) as client:
        for n, q in enumerate(questions[:FAULT_SEARCHES]):
            searches.append(await search_once(client, base_url, users[n % len(users)], q, use_cache=False))
        for n, q in enumerate(questions[FAULT_SEARCHES : FAULT_SEARCHES + n_chats]):
            chats.append(await chat_once(client, base_url, users[n % len(users)], f"faults-{n}", q, use_cache=False))
    return searches, chats


def bench_faults(base_url, users, dataset) -> dict:
    llm = httpx.get(f"{base_url}/health", headers=proxy_headers(), timeout=30).json()["llm"]  # no chats on a server without Claude
    searches, chats = asyncio.run(mixed(base_url, users, heldout_questions(dataset), FAULT_CHATS if llm else 0))
    ok = [s for s in searches if s["status"] == "ok"]
    return {
        "searches": len(searches), "search_errors": len(searches) - len(ok),
        "qdrant_retries": sum(s["retries"].get("qdrant", 0) for s in ok),
        "search_latency_s": percentiles([s["total_s"] for s in ok], (50, 95)),
        "chats": len(chats), "chat_errors": sum(c["status"] != "ok" for c in chats),
        "llm_retries": sum(c["done"]["retries"].get("llm", 0) for c in chats if c["status"] == "ok"),
        "qdrant_retries_in_chats": sum(c["done"]["retries"].get("qdrant", 0) for c in chats if c["status"] == "ok"),
        "chat_latency_s": percentiles([c["total_s"] for c in chats if c["status"] == "ok"], (50, 95)),
        "error_examples": [x["error"] for x in searches + chats if x["status"] != "ok"][:5],
    }


async def traffic(base_url, users, questions, stop: threading.Event) -> list[dict]:
    out = []
    async with httpx.AsyncClient(headers=proxy_headers(), timeout=60) as client:
        async def loop(user):
            n = 0
            while not stop.is_set():
                reply = await search_once(client, base_url, user, questions[n % len(questions)], use_cache=False)
                out.append({**reply, "at": time.time()})
                n += 1
                await asyncio.sleep(0.5)
        await asyncio.gather(*(loop(u) for u in users[:4]))
    return out


def bench_swap(base_url, users, dataset, subset, qdrant_url, tag) -> dict:
    from qdrant_client import QdrantClient

    from steadyrag.search import reindex

    stop = threading.Event()
    replies: list[dict] = []
    thread = threading.Thread(target=lambda: replies.extend(asyncio.run(traffic(base_url, users, heldout_questions(dataset), stop))))
    thread.start()
    time.sleep(5)
    started = time.time()
    vectors, docids, sha = reindex.load_bge_m3(dataset_dir(dataset), subset)
    result = reindex.reindex(QdrantClient(url=qdrant_url, timeout=120), vectors, docids, sha, tag=tag)
    swapped = time.time()
    time.sleep(20)  # the API reads the alias again within 10 s
    stop.set()
    thread.join()
    ok = [r for r in replies if r["status"] == "ok"]
    return {
        "reindex": result,
        "reindex_s": round(swapped - started, 1),
        "requests": len(replies),
        "errors": len(replies) - len(ok),
        "error_examples": [r["error"] for r in replies if r["status"] != "ok"][:5],
        "versions_seen": dict(Counter(r["index_version"] for r in ok)),
        "versions_after_swap": dict(Counter(r["index_version"] for r in ok if r["at"] > swapped + 10)),
        "latency_s": percentiles([r["total_s"] for r in ok], (50, 95)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("test", choices=["cache", "ratelimit", "faults", "swap"])
    parser.add_argument("dataset")
    parser.add_argument("--subset", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--users", required=True)
    parser.add_argument("--admin-key", help="for cache: the server's STEADYRAG_ADMIN_KEY")
    parser.add_argument("--qdrant-url", default="http://localhost:6333", help="for swap")
    parser.add_argument("--tag", default="swap", help="for swap: the new collection's tag")
    args = parser.parse_args()

    users = load_users(args.users)
    names = {"cache": "stage11_cache", "ratelimit": "stage11_ratelimit", "faults": "stage11_faults", "swap": "stage12_swap"}
    if args.test == "cache":
        result = bench_cache(args.base_url, users, args.dataset, args.admin_key)
    elif args.test == "ratelimit":
        result = bench_ratelimit(args.base_url, users)
    elif args.test == "faults":
        result = bench_faults(args.base_url, users, args.dataset)
    else:
        result = bench_swap(args.base_url, users, args.dataset, args.subset, args.qdrant_url, args.tag)
    health = httpx.get(f"{args.base_url}/health", headers=proxy_headers(), timeout=30).json()
    out = dataset_dir(args.dataset) / "results" / args.subset / f"{names[args.test]}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"base_url": args.base_url, "health": health, **result}, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

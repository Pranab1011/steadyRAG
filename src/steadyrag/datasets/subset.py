"""Build a fixed-size passage subset from a corpus too big to use whole.

The subset has three parts, each tagged in the output's `source` field:
- labelled: every passage judged for a question, relevant or not;
- sibling:  for each article holding a relevant passage, up to `siblings` more of its
            passages, the ones nearest by passage number to a relevant passage
            (ties go to the lower number). These are the hardest wrong answers;
- random:   a seeded uniform sample of everything else, filling up to `size`.
            Answer articles are kept out of it, so the sibling cap holds exactly.

The corpus is read once, as a stream, so memory stays bounded: labelled passages,
at most `siblings` candidates per answer article, and a reservoir of `size` passages.

Usage:
  python -m steadyrag.datasets.subset miracl-en [--size 100000] [--siblings 10]
         [--seed 0] [--shards 0-65]
"""

import argparse
import gzip
import hashlib
import heapq
import json
import random
import time
import urllib.request
from collections.abc import Iterable, Iterator

from steadyrag.datasets import dataset_dir, load_manifest
from steadyrag.datasets.qrels import load_qrels


def split_docid(docid: str) -> tuple[str, int]:
    """'23921#7' -> ('23921', 7)."""
    article, _, passage = docid.partition("#")
    return article, int(passage)


def build_subset(
    passages: Iterable[dict],
    labelled: set[str],
    relevant: set[str],
    size: int,
    siblings: int,
    seed: int,
) -> tuple[list[dict], dict]:
    """Return (subset sorted by docid, build stats)."""
    answer_positions: dict[str, list[int]] = {}
    for docid in relevant:
        article, n = split_docid(docid)
        answer_positions.setdefault(article, []).append(n)

    rng = random.Random(seed)
    kept_labelled: dict[str, dict] = {}
    # per answer article, a max-heap (by negated key) of the `siblings` nearest candidates
    candidates: dict[str, list] = {a: [] for a in answer_positions}
    reservoir: list[dict] = []
    pool_seen = 0
    corpus_size = 0

    for p in passages:
        corpus_size += 1
        docid = p["docid"]
        if docid in labelled:
            kept_labelled[docid] = p
            continue
        article, n = split_docid(docid)
        if article in answer_positions:
            if siblings:
                distance = min(abs(n - r) for r in answer_positions[article])
                item = (-distance, -n, docid, p)
                heap = candidates[article]
                if len(heap) < siblings:
                    heapq.heappush(heap, item)
                elif item > heap[0]:
                    heapq.heapreplace(heap, item)
            continue
        # reservoir sampling (Algorithm R): every pool passage ends up kept with equal chance
        if len(reservoir) < size:
            reservoir.append(p)
        else:
            j = rng.randrange(pool_seen + 1)
            if j < size:
                reservoir[j] = p
        pool_seen += 1

    chosen_siblings = [item[3] for heap in candidates.values() for item in heap]
    fill = size - len(kept_labelled) - len(chosen_siblings)
    if fill < 0:
        raise ValueError(
            f"size {size} is smaller than labelled ({len(kept_labelled)}) + siblings "
            f"({len(chosen_siblings)}); lower the sibling cap or raise the size"
        )
    random_part = rng.sample(reservoir, min(fill, len(reservoir)))

    subset = (
        [{**p, "source": "labelled"} for p in kept_labelled.values()]
        + [{**p, "source": "sibling"} for p in chosen_siblings]
        + [{**p, "source": "random"} for p in random_part]
    )
    subset.sort(key=lambda p: split_docid(p["docid"]))

    stats = {
        "corpus_passages_read": corpus_size,
        "subset_size": len(subset),
        "labelled": len(kept_labelled),
        "labelled_missing_from_corpus": sorted(labelled - kept_labelled.keys()),
        "answer_articles": len(answer_positions),
        "siblings": len(chosen_siblings),
        "answer_articles_with_fewer_siblings_than_cap": sum(
            len(h) < siblings for h in candidates.values()
        ),
        "random": len(random_part),
        "random_pool_size": pool_seen,
    }
    return subset, stats


def stream_shard(url: str) -> Iterator[dict]:
    """Yield passages from one gzipped JSONL shard without saving it to disk."""
    with urllib.request.urlopen(url, timeout=120) as resp, gzip.open(resp, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def shard_urls(corpus: dict, shards: range) -> list[str]:
    base = f"https://huggingface.co/datasets/{corpus['repo']}/resolve/{corpus['revision']}/"
    return [base + corpus["shard_pattern"].format(n=n) for n in shards]


def _parse_range(text: str) -> range:
    start, _, end = text.partition("-")
    return range(int(start), int(end or start) + 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset")
    parser.add_argument("--qrels", default="qrels-dev")
    parser.add_argument("--size", type=int, default=100_000)
    parser.add_argument("--siblings", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--shards", help="e.g. 0-65 (default: all) or 0 for a quick trial")
    args = parser.parse_args()

    manifest = load_manifest(args.dataset)
    corpus = manifest["corpus"]
    shards = _parse_range(args.shards) if args.shards else range(corpus["shards"])
    qrels = load_qrels(dataset_dir(args.dataset) / manifest["files"][args.qrels]["path"])
    labelled = {d for docs in qrels.values() for d in docs}
    relevant = {d for docs in qrels.values() for d, label in docs.items() if label > 0}

    def all_passages():
        for n, url in zip(shards, shard_urls(corpus, shards)):
            started = time.time()
            yield from stream_shard(url)
            print(f"shard {n} done in {time.time() - started:.0f}s", flush=True)

    subset, stats = build_subset(all_passages(), labelled, relevant, args.size, args.siblings, args.seed)

    name = f"subset-{args.size // 1000}k-sib{args.siblings}-seed{args.seed}"
    if args.shards:
        name += f"-shards{args.shards}"
    out_dir = dataset_dir(args.dataset) / "processed" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    passages_path = out_dir / "passages.jsonl"
    with open(passages_path, "w", encoding="utf-8") as f:
        for p in subset:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    info = {
        "dataset": args.dataset,
        "corpus_repo": corpus["repo"],
        "corpus_revision": corpus["revision"],
        "shards": [shards.start, shards.stop - 1],
        "qrels": args.qrels,
        "size": args.size,
        "sibling_cap": args.siblings,
        "seed": args.seed,
        "passages_sha256": hashlib.sha256(passages_path.read_bytes()).hexdigest(),
        **stats,
    }
    (out_dir / "build_info.json").write_text(json.dumps(info, indent=2) + "\n")
    summary = {k: v for k, v in info.items() if k != "labelled_missing_from_corpus"}
    print(json.dumps(summary, indent=2))
    print(f"labelled passages missing from corpus: {len(stats['labelled_missing_from_corpus'])}")
    print(f"wrote {passages_path}")


if __name__ == "__main__":
    main()

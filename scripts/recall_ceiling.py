"""The best recall@k any search could reach on a dataset's labels.

A perfect search puts every relevant passage first, so a question with r relevant
passages scores min(k, r) / r. Averaging that over questions gives the ceiling.

Usage: python scripts/recall_ceiling.py [dataset] [qrels-file-key] [k ...]
"""

import sys
from collections import Counter

from steadyrag.datasets import dataset_dir, load_manifest
from steadyrag.datasets.qrels import load_qrels, relevant_ids


def main(dataset: str, key: str, ks: list[int]):
    entry = load_manifest(dataset)["files"][key]
    qrels = load_qrels(dataset_dir(dataset) / entry["path"])
    rel = relevant_ids(qrels)
    counts = [len(docs) for docs in rel.values()]

    print(f"{dataset} / {key}")
    print(f"questions with labels: {len(qrels)}, with at least one relevant passage: {len(rel)}")
    print(f"judgments: {sum(len(d) for d in qrels.values())}, relevant: {sum(counts)}")
    print()
    for k in ks:
        ceiling = sum(min(k, r) / r for r in counts) / len(counts)
        over = sum(r > k for r in counts)
        print(f"recall@{k} ceiling: {ceiling:.4f}   ({over} questions have more than {k} relevant)")
    print()
    print("relevant passages per question -> number of questions")
    for r, n in sorted(Counter(counts).items()):
        print(f"  {r:>3}: {n}")


if __name__ == "__main__":
    args = sys.argv[1:]
    dataset = args[0] if args else "miracl-en"
    key = args[1] if len(args) > 1 else "qrels-dev"
    ks = [int(a) for a in args[2:]] or [5, 10, 50]
    main(dataset, key, ks)

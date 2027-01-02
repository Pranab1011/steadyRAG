"""Stage 12 (and stage 9's index): build the serving collection so a rerun is always safe.

The service searches the alias `passages`, never a collection directly. A run:
1. names a collection after what it holds: passages_<hash of the vectors' checksum,
   the model and the HNSW settings>[_<tag>]. The same inputs give the same name;
2. creates it if missing (M16, float16, ef_construct 100: the stage 5 choice) and
   upserts every vector with a point id derived from its passage id
   (uuid5("steadyrag:<docid>")), so writing a passage twice overwrites it;
3. waits for indexing, then checks it: points == passages, every passage id once,
   no id it should not hold;
4. moves the alias to it in one Qdrant call (delete + create alias in a single
   update_collection_aliases), so searches see the old index or the new, never neither;
5. deletes older passages_* collections except the one the alias just left.
Another corpus gets its own alias (reindex(alias="documents")), and its collections are
named after that alias, so step 5 only ever sees its own.
A check that fails stops the run before the alias moves.

Decisions:
- Rerunning with unchanged inputs upserts into the same collection; the check then shows
  whether anything was duplicated (it cannot be, as ids are derived from passage ids).
- A tag (--tag) builds a second collection from the same vectors, to test the alias swap
  under traffic in stage 12.
- The payload holds only the passage id; the service reads texts from passages.jsonl.

Output: data/<dataset>/results/<subset>/stage12_reindex.jsonl, one line per run.

Usage:
  python -m steadyrag.search.reindex miracl-en --subset subset-100k-sib10-seed0 --url http://localhost:6333
"""

import argparse
import hashlib
import json
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models

from steadyrag.datasets import dataset_dir

ALIAS = "passages"
MODEL = "bge-m3"
CONFIG = {"m": 16, "ef_construct": 100, "datatype": "float16", "distance": "dot"}
BATCH = 1000
NAMESPACE = uuid.NAMESPACE_URL
INDEX_TIMEOUT_S = 900


def point_id(docid: str) -> str:
    return str(uuid.uuid5(NAMESPACE, f"steadyrag:{docid}"))


def collection_name(passages_sha256: str, tag: str = "", alias: str = ALIAS) -> str:
    digest = hashlib.sha256(json.dumps({"passages": passages_sha256, "model": MODEL, **CONFIG}, sort_keys=True).encode())
    return f"{alias}_{digest.hexdigest()[:12]}" + (f"_{tag}" if tag else "")


def ensure_collection(client: QdrantClient, name: str, dims: int) -> bool:
    """Create the collection if it is missing; True if it was created."""
    if client.collection_exists(name):
        return False
    client.create_collection(
        name,
        vectors_config=models.VectorParams(size=dims, distance=models.Distance.DOT, datatype=models.Datatype.FLOAT16),
        hnsw_config=models.HnswConfigDiff(m=CONFIG["m"], ef_construct=CONFIG["ef_construct"]),
    )
    return True


def upsert(client: QdrantClient, name: str, vectors: np.ndarray, docids: list[str]) -> None:
    for start in range(0, len(docids), BATCH):
        ids = docids[start : start + BATCH]
        client.upsert(name, models.Batch(ids=[point_id(d) for d in ids], vectors=vectors[start : start + len(ids)].tolist(),
                                         payloads=[{"docid": d} for d in ids]), wait=True)


def wait_for_index(client: QdrantClient, name: str, expected: int, timeout_s: float = INDEX_TIMEOUT_S) -> float:
    """Share of vectors in the HNSW graph when indexing is done or the wait times out."""
    started = time.perf_counter()
    while True:
        info = client.get_collection(name)
        indexed = info.indexed_vectors_count or 0
        if (info.status == models.CollectionStatus.GREEN and indexed >= expected) or time.perf_counter() - started > timeout_s:
            return indexed / expected if expected else 1.0
        time.sleep(1)


def check(client: QdrantClient, name: str, docids: list[str]) -> dict:
    """Points, distinct passage ids, missing and unexpected ones, ids that do not match their passage."""
    seen, mismatched, offset = [], 0, None
    while True:
        points, offset = client.scroll(name, limit=5000, offset=offset, with_payload=["docid"], with_vectors=False)
        for p in points:
            seen.append(p.payload["docid"])
            mismatched += str(p.id) != point_id(p.payload["docid"])
        if offset is None:
            break
    expected = set(docids)
    count = client.count(name, exact=True).count
    return {
        "points": count,
        "passages": len(docids),
        "distinct_docids": len(set(seen)),
        "duplicates": len(seen) - len(set(seen)),
        "missing": len(expected - set(seen)),
        "unexpected": len(set(seen) - expected),
        "ids_not_from_docid": mismatched,
        "ok": count == len(docids) == len(set(seen)) == len(seen) and expected == set(seen) and mismatched == 0,
    }


def alias_target(client: QdrantClient, alias: str = ALIAS) -> str | None:
    return next((a.collection_name for a in client.get_aliases().aliases if a.alias_name == alias), None)


def swap_alias(client: QdrantClient, name: str, alias: str = ALIAS) -> str | None:
    """Point the alias at `name` in one call; return the collection it pointed at before."""
    previous = alias_target(client, alias)
    if previous == name:
        return previous
    operations = []
    if previous:
        operations.append(models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=alias)))
    operations.append(models.CreateAliasOperation(create_alias=models.CreateAlias(collection_name=name, alias_name=alias)))
    client.update_collection_aliases(change_aliases_operations=operations)
    return previous


def drop_old(client: QdrantClient, keep: set[str], alias: str = ALIAS) -> list[str]:
    """Delete this alias's older collections, never another alias's and never one in use."""
    own = re.compile(rf"{re.escape(alias)}_[0-9a-f]{{12}}(_.+)?")
    keep = keep | {a.collection_name for a in client.get_aliases().aliases}
    dropped = []
    for c in client.get_collections().collections:
        if own.fullmatch(c.name) and c.name not in keep:
            client.delete_collection(c.name)
            dropped.append(c.name)
    return dropped


def reindex(client: QdrantClient, vectors: np.ndarray, docids: list[str], passages_sha256: str, tag: str = "",
            alias: str = ALIAS, wait: bool = True) -> dict:
    """wait=False for embedded Qdrant (a folder or :memory:), which builds no HNSW graph."""
    if len(docids) != len(vectors):
        raise ValueError("passage ids and vectors differ in length")
    name = collection_name(passages_sha256, tag, alias)
    started = time.perf_counter()
    created = ensure_collection(client, name, vectors.shape[1])
    upsert(client, name, vectors, docids)
    upsert_s = time.perf_counter() - started
    indexed_share = wait_for_index(client, name, len(docids)) if wait else None
    result = {"collection": name, "created": created, "upsert_s": round(upsert_s, 1),
              "build_s": round(time.perf_counter() - started, 1),
              "indexed_share": None if indexed_share is None else round(indexed_share, 4),
              "check": check(client, name, docids)}
    if not result["check"]["ok"]:
        raise RuntimeError(f"{name} failed its check, alias not moved: {result['check']}")
    previous = swap_alias(client, name, alias)
    result.update(alias=alias, previous=previous, dropped=drop_old(client, {name, previous} - {None}, alias))
    return result


def load_bge_m3(base: Path, subset: str) -> tuple[np.ndarray, list[str], str]:
    d = base / "embeddings" / subset / MODEL
    info = json.loads((d / "info.json").read_text())
    return np.load(d / "passages.npy"), (d / "passage_ids.txt").read_text().split(), info["passages_sha256"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset")
    parser.add_argument("--subset", required=True)
    parser.add_argument("--url", help="Qdrant server URL (QDRANT_API_KEY is read from the environment)")
    parser.add_argument("--path", help="an embedded Qdrant folder instead of a server")
    parser.add_argument("--tag", default="", help="build a second collection from the same vectors")
    args = parser.parse_args()

    import os

    client = (QdrantClient(url=args.url, api_key=os.environ.get("QDRANT_API_KEY") or None, timeout=120)
              if args.url else QdrantClient(path=args.path))
    base = dataset_dir(args.dataset)
    vectors, docids, sha = load_bge_m3(base, args.subset)
    result = {"ts": datetime.now(timezone.utc).isoformat(), "tag": args.tag,
              **reindex(client, vectors, docids, sha, args.tag, wait=bool(args.url))}
    out = base / "results" / args.subset / "stage12_reindex.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "a") as f:
        f.write(json.dumps(result) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

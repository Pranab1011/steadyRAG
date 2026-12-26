"""Embed a passage subset and the questions with one model, and save the vectors.

Decisions:
- Passage text is "title\\ntext". Many passages make no sense without their article
  title ("It was released in 1813...").
- Inputs are cut at 512 tokens for both models. 95% of passages are under ~250 tokens,
  and e5 cannot read more than 512.
- Each model gets the prefixes it was trained with (e5: "query: " / "passage: ").
  For a model with a query prefix, questions are also embedded without it, because
  SteadyVec's translators were trained on plain text; stage 13 tests both.
- Vectors are normalised, so a dot product is cosine similarity, and saved as float32.
  The model runs in float16 on a GPU.
- sentence-transformers sorts each batch by length before encoding, which cuts the
  padding a batch carries. Output comes back in input order.

Output, in data/<dataset>/embeddings/<subset>/<model>/:
  passages.npy, passage_ids.txt, queries.npy, query_ids.txt,
  queries_noprefix.npy (models with a query prefix only), info.json

Usage:
  python -m steadyrag.embed miracl-en --subset subset-100k-sib10-seed0 --model bge-m3
A finished run for the same subset, model and settings is skipped unless --force is given.
"""

import argparse
import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from steadyrag.datasets import dataset_dir, load_manifest
from steadyrag.datasets.topics import load_topics


@dataclass(frozen=True)
class EmbeddingModel:
    key: str
    hf_id: str
    revision: str
    pooling: str  # set by the model's own sentence-transformers config; recorded here
    query_prefix: str = ""
    passage_prefix: str = ""
    max_tokens: int = 512


MODELS = {
    m.key: m
    for m in [
        EmbeddingModel(
            key="bge-m3",
            hf_id="BAAI/bge-m3",
            revision="5617a9f61b028005a4858fdac845db406aefb181",
            pooling="cls",
        ),
        EmbeddingModel(
            key="e5-large",
            hf_id="intfloat/multilingual-e5-large",
            revision="3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3",
            pooling="mean",
            query_prefix="query: ",
            passage_prefix="passage: ",
        ),
    ]
}


def passage_text(passage: dict, model: EmbeddingModel) -> str:
    return f"{model.passage_prefix}{passage['title']}\n{passage['text']}"


def query_text(question: str, model: EmbeddingModel, prefix: bool = True) -> str:
    return f"{model.query_prefix if prefix else ''}{question}"


def encode(encoder, texts: list[str], batch_size: int) -> np.ndarray:
    """Encode with a sentence-transformers model (or anything with the same `encode`)."""
    vectors = encoder.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )
    return np.asarray(vectors, dtype=np.float32)


def load_encoder(model: EmbeddingModel, device: str):
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(model.hf_id, revision=model.revision, device=device)
    encoder.max_seq_length = model.max_tokens
    if device == "cuda":
        encoder.half()
    return encoder


def read_passages(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def embed_subset(encoder, model, passages, topics, out_dir: Path, batch_size: int) -> dict:
    """Embed passages and questions, write the files, return timing stats."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {}

    started = time.perf_counter()
    passage_vectors = encode(encoder, [passage_text(p, model) for p in passages], batch_size)
    elapsed = time.perf_counter() - started
    stats["passage_seconds"] = round(elapsed, 2)
    stats["passages_per_second"] = round(len(passages) / elapsed, 1)
    np.save(out_dir / "passages.npy", passage_vectors)
    (out_dir / "passage_ids.txt").write_text("\n".join(p["docid"] for p in passages) + "\n")

    questions = list(topics.values())
    started = time.perf_counter()
    np.save(out_dir / "queries.npy", encode(encoder, [query_text(q, model) for q in questions], batch_size))
    stats["query_seconds"] = round(time.perf_counter() - started, 2)
    if model.query_prefix:
        plain = [query_text(q, model, prefix=False) for q in questions]
        np.save(out_dir / "queries_noprefix.npy", encode(encoder, plain, batch_size))
    (out_dir / "query_ids.txt").write_text("\n".join(topics) + "\n")

    stats["passages"] = len(passages)
    stats["queries"] = len(questions)
    stats["dimensions"] = int(passage_vectors.shape[1])
    return stats


OUTPUT_FILES = ["passages.npy", "passage_ids.txt", "queries.npy", "query_ids.txt", "info.json"]


def is_current(out_dir: Path, passages_sha256: str, model: EmbeddingModel) -> bool:
    """True if out_dir holds a finished run for this exact subset and model settings."""
    files = OUTPUT_FILES + (["queries_noprefix.npy"] if model.query_prefix else [])
    if not all((out_dir / f).exists() for f in files):
        return False
    info = json.loads((out_dir / "info.json").read_text())
    return info.get("passages_sha256") == passages_sha256 and info.get("model") == asdict(model)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset")
    parser.add_argument("--subset", required=True)
    parser.add_argument("--model", required=True, choices=sorted(MODELS))
    parser.add_argument("--topics", default="topics-dev")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default=None, help="cuda, mps or cpu (default: best available)")
    parser.add_argument("--force", action="store_true", help="re-embed even if a matching run exists")
    args = parser.parse_args()

    import torch

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = MODELS[args.model]
    manifest = load_manifest(args.dataset)
    base = dataset_dir(args.dataset)

    passages_path = base / "processed" / args.subset / "passages.jsonl"
    passages_sha256 = hashlib.sha256(passages_path.read_bytes()).hexdigest()
    expected = manifest.get("subsets", {}).get(args.subset, {}).get("passages_sha256")
    if expected and passages_sha256 != expected:
        raise ValueError(f"{passages_path} does not match the manifest checksum; rebuild the subset")

    passages = read_passages(passages_path)
    topics = load_topics(base / manifest["files"][args.topics]["path"])
    out_dir = base / "embeddings" / args.subset / model.key
    if not args.force and is_current(out_dir, passages_sha256, model):
        print(f"{model.key}: already embedded for this subset, skipping ({out_dir})")
        return
    # info.json is written last, so a run that dies midway is never mistaken for a finished one.
    (out_dir / "info.json").unlink(missing_ok=True)

    encoder = load_encoder(model, device)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    stats = embed_subset(encoder, model, passages, topics, out_dir, args.batch_size)

    info = {
        "dataset": args.dataset,
        "subset": args.subset,
        "passages_sha256": passages_sha256,
        "topics": args.topics,
        "model": asdict(model),
        "device": device,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "dtype": "float16" if device == "cuda" else "float32",
        "batch_size": args.batch_size,
        "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device == "cuda" else None,
        "text_format": "passage_prefix + title + '\\n' + text",
        **stats,
    }
    (out_dir / "info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()

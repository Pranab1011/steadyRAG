"""Cut parsed pages into chunks.

Fixed-size chunks with LangChain's RecursiveCharacterTextSplitter: up to `size` tokens,
cutting at a paragraph break if it can, then a line break, a sentence end, a space.
Consecutive chunks share up to `overlap` tokens, so a fact on a cut is whole in one of them.

- Tokens are counted with the tokenizer bge-m3 and its reranker share.
- A chunk never crosses a page, so every chunk has exactly one page label.
- A chunk ID is '<page ID>/<n>'. An empty page gives no chunks.
- With --pictures, each useful picture description (steadyrag.pictures) is a chunk of its
  own, '<page ID>/picture-<n>', with the picture's file so an answer can show the original.

Output: data/<dataset>/chunks/<name>/chunks.jsonl, rows {"docid", "pages", "text"}.

Usage: python -m steadyrag.chunking --parser stored-text [--size 512] [--overlap 64] [--pictures]
"""

import argparse
from collections.abc import Callable
from functools import lru_cache

from steadyrag.datasets import dataset_dir
from steadyrag.datasets.ohrbench import NAME, load_jsonl, write_jsonl
from steadyrag.search.rerank import RERANKER

SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


@lru_cache(maxsize=1)
def _tokenizer():
    from tokenizers import Tokenizer

    return Tokenizer.from_pretrained(RERANKER.hf_id, revision=RERANKER.revision)


def count_tokens(text: str) -> int:
    return len(_tokenizer().encode(text, add_special_tokens=False).ids)


def fixed_chunks(pages: list[dict], size: int, overlap: int, count: Callable[[str], int] = count_tokens) -> list[dict]:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size, chunk_overlap=overlap, length_function=count, separators=SEPARATORS, keep_separator="end"
    )
    return [
        {"docid": f"{p['page_id']}/{n}", "pages": [p["page_id"]], "text": text}
        for p in pages
        for n, text in enumerate(splitter.split_text(p["text"]))
    ]


@lru_cache(maxsize=None)
def _cached_count(text: str) -> int:
    return count_tokens(text)


def cut_to(text: str, tokens: int) -> str:
    offsets = _tokenizer().encode(text, add_special_tokens=False).offsets
    return text if len(offsets) <= tokens else text[: offsets[tokens - 1][1]]


def fill(pieces: list[dict], budget: int) -> list[dict]:
    """The pieces that fit in `budget` tokens, in order, the last one cut short."""
    out = []
    for piece in pieces:
        if budget <= 0:
            break
        size = _cached_count(piece["text"])
        out.append(piece if size <= budget else {**piece, "text": cut_to(piece["text"], budget)})
        budget -= size
    return out


def picture_chunks(crops: list[dict], descriptions: dict[str, dict]) -> list[dict]:
    chunks = []
    for crop in crops:
        record = descriptions.get(crop["file"])
        if record and record["useful"] and record["description"].strip():
            n = crop["file"].rsplit("-", 1)[1].removesuffix(".png")
            chunks.append({"docid": f"{crop['page_id']}/picture-{n}", "pages": [crop["page_id"]],
                           "text": record["description"], "picture": crop["file"]})
    return chunks


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parser", required=True)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=64)
    parser.add_argument("--pictures", action="store_true")
    args = parser.parse_args()

    root = dataset_dir(NAME)
    pages = load_jsonl(root / "parsed" / args.parser / "pages.jsonl")
    chunks = fixed_chunks(pages, args.size, args.overlap)
    name = f"{args.parser}-fixed{args.size}-{args.overlap}"
    if args.pictures:
        described = {r["id"]: r for r in load_jsonl(root / "pictures" / "descriptions.jsonl") if "error" not in r}
        crops = [c for c in load_jsonl(root / "parsed" / args.parser / "crops.jsonl") if c["kind"] == "picture"]
        chunks += picture_chunks(crops, described)
        name += "-pictures"
    out = root / "chunks" / name
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "chunks.jsonl", chunks)
    tokens = sorted(count_tokens(c["text"]) for c in chunks)
    print(f"{name}: {len(chunks)} chunks from {len({c['pages'][0] for c in chunks})} pages; "
          f"tokens total {sum(tokens):,}, median {tokens[len(tokens) // 2]}, max {tokens[-1]}")


if __name__ == "__main__":
    main()

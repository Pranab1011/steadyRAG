"""Phase 1's documents behind the API: what changes when the corpus is PDF pages, not Wikipedia.

STEADYRAG_KIND=documents serves the setup phase 1 measured and chose:
- the chunks are 512-token pieces of pages and descriptions of pictures, searched without a
  title, and both models read up to 1,280 tokens (steadyrag.search.pages);
- the answer gets the first 2,000 tokens of results instead of five passages, and the
  original picture after each picture description;
- the prompt, the JSON reply and the settings are page_answers', the ones that were judged.

Decisions:
- The reply is JSON, so it can't be streamed as it is written: /chat sends the finished
  answer as one token event. Streaming would need another reply format, and a new measurement.
- A passage's title is its file and page, and a citation is a chunk ID, so /search and /chat
  keep one shape for both corpora. Numbers in the answer, like [2], are the passages' ranks.
- A reply that fails the schema is asked once more, as in phase 1.
- A picture that can't be read is logged and left out; its description is still there.
"""

import asyncio
import logging
import time
from pathlib import Path

from steadyrag import page_answers
from steadyrag.answer import WITH_FALLBACKS
from steadyrag.datasets.ohrbench import load_jsonl
from steadyrag.eval.context import BUDGET, SETS
from steadyrag.service import answering
from steadyrag.service.reliability import Faults

log = logging.getLogger("steadyrag.documents")

CHUNKS = SETS["512"]
REWRITE_SYSTEM = answering.REWRITE_SYSTEM.replace(
    "a Wikipedia search engine", "a search engine over documents such as company reports, manuals, laws, papers and news")


def chunks_file(base: Path, name: str) -> Path:
    return base / "chunks" / name / "chunks.jsonl"


def pictures_dir(base: Path) -> Path:
    return base / "pictures" / "served"


def load_chunks(base: Path, name: str) -> dict[str, dict]:
    return {c["docid"]: {**c, "title": page_answers.label(c["pages"][0])} for c in load_jsonl(chunks_file(base, name))}


def read_pictures(folder: Path, sources: list[dict]) -> dict[str, bytes]:
    pictures = {}
    for name in [s["picture"] for s in sources if "picture" in s][: page_answers.MAX_PICTURES]:
        try:
            pictures[name] = (folder / name).read_bytes()
        except OSError:
            log.exception("could not read picture %s", name)
    return pictures


async def stream_answer(client, question: str, passages: list[dict], model: str, effort: str, retries: int,
                        faults: Faults, counter: dict, pictures: Path):
    """The same events as answering.stream_answer, with the whole answer in one token event."""
    started = time.perf_counter()
    images = await asyncio.to_thread(read_pictures, pictures, passages)
    request = page_answers.request_for(question, passages, images, model, effort)
    if model in WITH_FALLBACKS:
        request.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")
    usage = {"input": 0, "output": 0, "cache_read": 0, "cache_creation": 0}
    for _ in range(2):
        response = await answering.create_with_retries(client, request, retries, faults, counter)
        usage = {k: usage[k] + v for k, v in answering.usage_of(response).items()}
        if response.stop_reason != "schema_enforcement_failed":
            break

    if response.stop_reason == "refusal":
        reply = {"refused": True, "short_answer": "", "answer": "", "citations": []}
    else:
        reply = page_answers.read_reply(response)
        if "error" in reply:
            raise RuntimeError(reply["error"])
    cited = list(dict.fromkeys(passages[n - 1]["docid"] for n in reply["citations"] if 1 <= n <= len(passages)))
    elapsed = round((time.perf_counter() - started) * 1000, 1)
    yield "token", reply["answer"]
    for docid in cited:
        yield "citation", docid
    yield "done", {
        "answer": reply["answer"],
        "short_answer": reply["short_answer"],
        "refused": reply["refused"],
        "citations": cited,
        "stop_reason": response.stop_reason,
        "answered_by": response.model,
        "usage": usage,
        "first_token_ms": elapsed,
        "llm_ms": elapsed,
    }

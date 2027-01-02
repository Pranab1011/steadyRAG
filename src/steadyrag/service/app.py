"""Stage 9: the FastAPI app.

Endpoints:
- GET /health: is the index reachable, and which index, model and cache settings serve.
- POST /search {user_id, query, k}: retrieval only (no Claude), the reranked top k (up
  to 50), with timings. Free to call, so stage 9 scores the served retriever with it.
- POST /chat {session_id, user_id, message, use_cache}: Server-Sent Events.
    event: meta      request id, the standalone question, the top 5 passages, cached or not
    event: token     a piece of the answer text
    event: citation  a passage the answer cites
    event: done      the whole answer, refused, citations, timings, tokens, cost
    event: error     what went wrong (the stream then ends)
- POST /admin/cache/clear: only with STEADYRAG_ADMIN_KEY, for the stage 11 cache test.

Decisions:
- Every request needs "Authorization: Bearer <key>" from keys.py, and the body's user_id
  must be the key's user: 401 without a known key, 403 for someone else's user id, 429
  over the rate limit (with Retry-After).
- History: the last `history_turns` (3) question/answer pairs per (user, session), in
  memory for an hour. A follow-up is rewritten into a standalone question before search.
  History is lost on restart and is not shared between servers.
- The answer cache is checked after the rewrite, so a follow-up that rewrites to a
  question asked before is a hit. A hit is streamed as one token event.
- Retrieval runs in a worker thread (its models lock themselves); Claude is called with
  the async client, so slow answers do not hold a thread.
- STEADYRAG_KIND=documents swaps the corpus, the prompts and the answer step (documents.py);
  everything else here is shared.
- One process (uvicorn workers=1): the caches, history and rate limits live in memory.
"""

import asyncio
import json
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import partial

from cachetools import TTLCache
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from steadyrag.answer import PRICE_PER_MTOK
from steadyrag.datasets import dataset_dir
from steadyrag.service import answering, documents, keys as keyfile
from steadyrag.service.cache import Cache, answer_key
from steadyrag.service.config import Settings
from steadyrag.service.reliability import Faults, RateLimiter
from steadyrag.service.traces import open_sink, safe_write


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=128)
    user_id: str = Field(min_length=1, max_length=128)
    message: str = Field(min_length=1, max_length=2000)
    use_cache: bool = True


class SearchRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=128)
    query: str = Field(min_length=1, max_length=2000)
    use_cache: bool = True
    k: int = Field(default=5, ge=1, le=50)


@dataclass
class Components:
    retriever: object
    llm: object | None  # an anthropic.AsyncAnthropic; None turns /chat off
    keys: dict[str, str]
    traces: object
    embedding_cache: Cache | None = None
    answer_cache: Cache | None = None
    faults: Faults = field(default_factory=lambda: Faults({}))


def build_components(settings: Settings) -> Components:
    """Load the models, index and clients named by the settings."""
    from steadyrag.service.retrieval import load_retriever

    if not settings.keys_file:
        raise ValueError("set STEADYRAG_KEYS_FILE (python -m steadyrag.service.keys) so requests can be checked")
    base = dataset_dir(settings.dataset)
    embedding_cache = Cache(settings.cache_size, settings.cache_ttl_s) if settings.cache else None
    answer_cache = Cache(settings.cache_size, settings.cache_ttl_s) if settings.cache else None
    faults = Faults(settings.faults)
    return Components(
        retriever=load_retriever(settings, base, embedding_cache, faults),
        llm=make_llm_client(settings),
        keys=keyfile.load_keys(settings.keys_file),
        traces=open_sink(settings, base),
        embedding_cache=embedding_cache,
        answer_cache=answer_cache,
        faults=faults,
    )


def make_llm_client(settings: Settings):
    """The async Claude client, with the SDK's retries off (reliability.py retries instead)."""
    if not settings.llm:
        return None
    import anthropic

    return anthropic.AsyncAnthropic(max_retries=0, timeout=anthropic.Timeout(settings.llm_timeout_s, connect=5.0))


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def create_app(settings: Settings, components: Components | None = None) -> FastAPI:
    state = {"c": components}
    history: TTLCache = TTLCache(maxsize=10_000, ttl=3600)
    limiter = RateLimiter(settings.rate_limit_per_min)
    stream_answer, rewrite_system = answering.stream_answer, answering.REWRITE_SYSTEM
    if settings.kind == "documents":
        stream_answer = partial(documents.stream_answer, pictures=documents.pictures_dir(dataset_dir(settings.dataset)))
        rewrite_system = documents.REWRITE_SYSTEM

    @asynccontextmanager
    async def lifespan(app):
        if state["c"] is None:
            state["c"] = await asyncio.to_thread(build_components, settings)
        yield

    app = FastAPI(title="steadyRAG", lifespan=lifespan)

    def c() -> Components:
        return state["c"]

    def authorise(authorization: str | None, user_id: str) -> None:
        key = (authorization or "").removeprefix("Bearer ").strip()
        owner = keyfile.user_for(key, c().keys) if key else None
        if owner is None:
            raise HTTPException(401, "unknown API key")
        if owner != user_id:
            raise HTTPException(403, "this key belongs to another user")
        allowed, wait = limiter.allow(user_id)
        if not allowed:
            raise HTTPException(429, "rate limit reached", headers={"Retry-After": str(max(1, round(wait)))})

    def write_trace(trace: dict) -> None:
        if getattr(c().traces, "remote", False):  # a database round trip: off the event loop
            asyncio.get_running_loop().run_in_executor(None, safe_write, c().traces, trace)
        else:
            safe_write(c().traces, trace)

    @app.get("/health")
    async def health():
        try:
            version = await asyncio.to_thread(c().retriever.index_version)
        except Exception as error:
            return JSONResponse({"status": "down", "error": f"{type(error).__name__}: {error}"}, status_code=503)
        return {"status": "ok", "kind": settings.kind, "index_version": version, "model": settings.model,
                "llm": c().llm is not None, "cache": settings.cache, "passages": len(c().retriever.passages),
                "embedding": {"main": "bge-m3", "backup": "e5-large + translator" if c().retriever.embedder else None,
                              "on_backup": c().retriever.on_backup()},
                "embedding_cache": c().embedding_cache.stats() if c().embedding_cache else None,
                "answer_cache": c().answer_cache.stats() if c().answer_cache else None}

    @app.post("/admin/cache/clear")
    async def clear_cache(x_admin_key: str | None = Header(default=None)):
        if not settings.admin_key or x_admin_key != settings.admin_key:
            raise HTTPException(404)
        for cache in (c().embedding_cache, c().answer_cache):
            if cache:
                cache.clear()
        return {"cleared": True}

    @app.post("/search")
    async def search(body: SearchRequest, authorization: str | None = Header(default=None)):
        authorise(authorization, body.user_id)
        request_id = uuid.uuid4().hex
        started = time.perf_counter()
        trace = {"request_id": request_id, "ts": now_iso(), "endpoint": "search", "user_id": body.user_id,
                 "query": body.query, "status": "ok", "error": None}
        try:
            found = await asyncio.to_thread(c().retriever.retrieve, body.query, body.use_cache and settings.cache, body.k)
        except Exception as error:
            trace.update(status="error", error=f"{type(error).__name__}: {error}",
                         timings_ms={"total": round((time.perf_counter() - started) * 1000, 2)})
            write_trace(trace)
            raise HTTPException(503, trace["error"])
        timings = {**found.timings_ms, "total": round((time.perf_counter() - started) * 1000, 2)}
        trace.update(timings_ms=timings, passage_ids=[p["docid"] for p in found.passages], cache=found.cache,
                     retries=found.retries, index_version=found.index_version, embedded_by=found.embedded_by,
                     cost_usd=0.0)
        write_trace(trace)
        return {"request_id": request_id, "index_version": found.index_version, "passages": found.passages,
                "timings_ms": timings, "cache": found.cache, "retries": found.retries, "embedded_by": found.embedded_by}

    @app.post("/chat")
    async def chat(body: ChatRequest, authorization: str | None = Header(default=None)):
        authorise(authorization, body.user_id)
        return StreamingResponse(chat_events(body), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    async def chat_events(body: ChatRequest):
        comp = c()
        request_id = uuid.uuid4().hex
        started = time.perf_counter()
        use_cache = body.use_cache and settings.cache and comp.answer_cache is not None
        timings, usage, retries = {}, {"input": 0, "output": 0, "cache_read": 0, "cache_creation": 0}, {}
        trace = {"request_id": request_id, "ts": now_iso(), "endpoint": "chat", "user_id": body.user_id,
                 "session_id": body.session_id, "message": body.message, "model": settings.model, "status": "ok",
                 "error": None, "cache": {"answer": "off", "embedding": "off"}, "retries": retries}

        def add_usage(u):
            for k in usage:
                usage[k] += u[k]

        try:
            if comp.llm is None:
                raise RuntimeError("this server runs without Claude (STEADYRAG_LLM=0); use /search")
            session = (body.user_id, body.session_id)
            turns = list(history.get(session, []))
            question = body.message
            if turns:
                t = time.perf_counter()
                question, u = await answering.rewrite(comp.llm, turns, body.message, settings.model,
                                                      settings.llm_retries, comp.faults, retries, rewrite_system)
                add_usage(u)
                timings["rewrite"] = round((time.perf_counter() - t) * 1000, 2)
            trace.update(query=question, rewritten=question != body.message)

            index_version = await asyncio.to_thread(comp.retriever.index_version)
            key = answer_key(question, index_version, settings.model)
            cached = comp.answer_cache.get(key) if use_cache else None
            trace["index_version"] = index_version
            if use_cache:
                trace["cache"]["answer"] = "hit" if cached else "miss"

            if cached:
                trace["cache"]["embedding"] = "not needed"
                yield sse("meta", {"request_id": request_id, "question": question, "cached": True,
                                   "passages": cached["passages"]})
                timings["llm_first_token"] = round((time.perf_counter() - started) * 1000, 2)
                yield sse("token", {"text": cached["answer"]})
                result = {**cached}
            else:
                found = await asyncio.to_thread(comp.retriever.retrieve, question, use_cache)
                timings.update(found.timings_ms)
                retries.update({k: retries.get(k, 0) + v for k, v in found.retries.items()})
                trace["cache"]["embedding"] = found.cache["embedding"]
                trace["embedded_by"] = found.embedded_by
                passages = [{k: p[k] for k in ("rank", "docid", "title")} for p in found.passages]
                yield sse("meta", {"request_id": request_id, "question": question, "cached": False, "passages": passages})
                result = None
                async for kind, value in stream_answer(comp.llm, question, found.passages, settings.model,
                                                       settings.effort, settings.llm_retries, comp.faults, retries):
                    if kind == "token":
                        if "llm_first_token" not in timings:
                            timings["llm_first_token"] = round((time.perf_counter() - started) * 1000, 2)
                        yield sse("token", {"text": value})
                    elif kind == "citation":
                        yield sse("citation", {"docid": value})
                    else:
                        result = value
                add_usage(result["usage"])
                timings["llm"] = result["llm_ms"]
                result = {"answer": result["answer"], "refused": result["refused"], "citations": result["citations"],
                          "stop_reason": result["stop_reason"], "answered_by": result["answered_by"],
                          "short_answer": result.get("short_answer"), "passages": passages}
                if use_cache and result["stop_reason"] == "end_turn":
                    comp.answer_cache.put(key, result)

            history[session] = (turns + [(body.message, result["answer"])])[-settings.history_turns:]
            timings["total"] = round((time.perf_counter() - started) * 1000, 2)
            cost = answering.price(settings.model, usage)
            trace.update(passage_ids=[p["docid"] for p in result["passages"]], refused=result["refused"],
                         citations=result["citations"], answer=result["answer"], answered_by=result.get("answered_by"),
                         stop_reason=result.get("stop_reason"))
            yield sse("done", {"request_id": request_id, "question": question, "answer": result["answer"],
                               "short_answer": result["short_answer"], "refused": result["refused"],
                               "citations": result["citations"],
                               "cached": bool(cached), "timings_ms": timings, "tokens": usage, "cost_usd": cost,
                               "retries": retries})
        except Exception as error:
            trace.update(status="error", error=f"{type(error).__name__}: {error}")
            yield sse("error", {"request_id": request_id, "error": trace["error"]})
        except (asyncio.CancelledError, GeneratorExit):
            trace.update(status="client disconnected")
            raise
        finally:
            timings.setdefault("total", round((time.perf_counter() - started) * 1000, 2))
            trace.update(timings_ms=timings, tokens=usage, cost_usd=answering.price(settings.model, usage))
            write_trace(trace)

    app.state.settings = settings
    app.state.history = history
    return app


def main():
    import os

    import uvicorn

    settings = Settings.from_env()
    if settings.model not in PRICE_PER_MTOK:
        raise ValueError(f"no price for {settings.model}; add it to steadyrag.answer.PRICE_PER_MTOK")
    uvicorn.run(create_app(settings), host=os.environ.get("STEADYRAG_HOST", "127.0.0.1"),
                port=int(os.environ.get("PORT", "8000")), workers=1, log_level="warning")


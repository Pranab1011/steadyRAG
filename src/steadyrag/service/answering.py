"""Stage 9: rewrite follow-ups into standalone questions, and stream cited answers from Claude.

Decisions:
- Passages go to Claude as `search_result` blocks with citations enabled, so citations
  are structured (which passage, which text) instead of "[2]" written into the prose.
  Stage 8 asked for JSON; JSON output and citations cannot be combined, so here a refusal
  is a reply that starts with REFUSAL_MARKER, which the prompt asks for when the passages
  do not hold the answer. An answer with no citation is counted separately.
- The answer request carries only the standalone question and its passages, not the chat
  history. The history is used once, to rewrite the message (the same model, effort low,
  a JSON reply), and the rewrite is what gets searched, cached and answered.
- Same model, effort and max_tokens as stage 8 (claude-haiku-5-5, medium, 4000), so
  stage 10's judgement of stage 8 answers carries over as far as the prompts allow.
  Thinking runs before the first text token, so it is part of time to first token.
- Opus and Sonnet get server-side fallbacks as in stage 8; Haiku has none.
- Cost uses the answering model's prices (answer.PRICE_PER_MTOK) and ignores prompt
  caching: a system prompt and five passages are below the minimum cacheable length.
"""

import asyncio
import json
import time

from steadyrag.answer import MAX_TOKENS, WITH_FALLBACKS, cost_usd
from steadyrag.service.reliability import Faults, backoff_seconds, is_retryable_llm_error

REFUSAL_MARKER = "NO ANSWER:"

SYSTEM = f"""You answer questions using only the search results in the user's message. They are Wikipedia passages.

- If the search results contain the answer, write it in one to three sentences.
- If they do not contain enough to answer, start your reply with "{REFUSAL_MARKER}" and say in one sentence what is missing. Do not answer from your own knowledge, even if you know the answer.
- Use no facts that are not in the search results."""

REWRITE_SYSTEM = """You turn the last message of a conversation into one standalone question for a Wikipedia search engine.

- Replace pronouns and references ("she", "that war", "the second one") with what they refer to in the conversation.
- Keep the user's own words where you can, and add nothing they did not ask.
- If the message already stands alone, return it unchanged."""

REWRITE_SCHEMA = {
    "type": "object",
    "properties": {"question": {"type": "string"}},
    "required": ["question"],
    "additionalProperties": False,
}


def search_results(passages: list[dict]) -> list[dict]:
    return [{"type": "search_result", "source": p["docid"], "title": p["title"],
             "content": [{"type": "text", "text": p["text"]}], "citations": {"enabled": True}} for p in passages]


def answer_request(question: str, passages: list[dict], model: str, effort: str) -> dict:
    req = {
        "model": model,
        "max_tokens": MAX_TOKENS,
        "system": SYSTEM,
        "messages": [{"role": "user", "content": search_results(passages) + [{"type": "text", "text": question}]}],
        "output_config": {"effort": effort},
    }
    if model in WITH_FALLBACKS:
        req.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")
    return req


def rewrite_request(history: list[tuple[str, str]], message: str, model: str, system: str = REWRITE_SYSTEM) -> dict:
    turns = "\n".join(f"User: {u}\nAssistant: {a}" for u, a in history)
    return {
        "model": model,
        "max_tokens": 1000,
        "system": system,
        "messages": [{"role": "user", "content": f"Conversation:\n{turns}\n\nLast message: {message}"}],
        "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": REWRITE_SCHEMA}},
    }


def usage_of(message) -> dict:
    u = message.usage
    return {
        "input": u.input_tokens,
        "output": u.output_tokens,
        "cache_read": getattr(u, "cache_read_input_tokens", 0) or 0,
        "cache_creation": getattr(u, "cache_creation_input_tokens", 0) or 0,
    }


async def create_with_retries(client, request: dict, retries: int, faults: Faults, counter: dict):
    """One whole reply (no streaming), asked again after an error worth retrying."""
    for attempt in range(retries + 1):
        try:
            faults.maybe_fail("llm")
            return await client.beta.messages.create(**request)
        except Exception as error:
            if attempt == retries or not is_retryable_llm_error(error):
                raise
            counter["llm"] = counter.get("llm", 0) + 1
            await asyncio.sleep(backoff_seconds(attempt))


async def rewrite(client, history: list[tuple[str, str]], message: str, model: str, retries: int,
                  faults: Faults, counter: dict, system: str = REWRITE_SYSTEM) -> tuple[str, dict]:
    """(standalone question, usage). Falls back to the message itself if the reply is unusable."""
    request = rewrite_request(history, message, model, system)
    response = await create_with_retries(client, request, retries, faults, counter)
    usage = usage_of(response)
    text = next((b.text for b in response.content if b.type == "text"), "")
    try:
        question = json.loads(text)["question"].strip()
    except (json.JSONDecodeError, KeyError, TypeError):
        question = ""
    return question or message, usage


async def stream_answer(client, question: str, passages: list[dict], model: str, effort: str, retries: int,
                        faults: Faults, counter: dict):
    """Yield ("token", text), ("citation", docid) and finally ("done", summary)."""
    started = time.perf_counter()
    first_token_ms = None
    for attempt in range(retries + 1):
        emitted = False
        text_parts, cited = [], []
        try:
            faults.maybe_fail("llm")
            async with client.beta.messages.stream(**answer_request(question, passages, model, effort)) as stream:
                async for event in stream:
                    if event.type != "content_block_delta":
                        continue
                    if event.delta.type == "text_delta" and event.delta.text:
                        if first_token_ms is None:
                            first_token_ms = round((time.perf_counter() - started) * 1000, 1)
                        emitted = True
                        text_parts.append(event.delta.text)
                        yield "token", event.delta.text
                    elif event.delta.type == "citations_delta":
                        index = getattr(event.delta.citation, "search_result_index", None)
                        if index is not None and 0 <= index < len(passages):
                            docid = passages[index]["docid"]
                            if docid not in cited:
                                cited.append(docid)
                                emitted = True
                                yield "citation", docid
                final = await stream.get_final_message()
            break
        except Exception as error:
            if emitted or attempt == retries or not is_retryable_llm_error(error):
                raise
            counter["llm"] = counter.get("llm", 0) + 1
            await asyncio.sleep(backoff_seconds(attempt))

    text = "".join(text_parts).strip()
    refused = text.startswith(REFUSAL_MARKER) or final.stop_reason == "refusal"
    usage = usage_of(final)
    yield "done", {
        "answer": text[len(REFUSAL_MARKER):].strip() if text.startswith(REFUSAL_MARKER) else text,
        "refused": refused,
        "citations": cited,
        "stop_reason": final.stop_reason,
        "answered_by": final.model,
        "usage": usage,
        "first_token_ms": first_token_ms,
        "llm_ms": round((time.perf_counter() - started) * 1000, 1),
    }


def price(model: str, usage: dict) -> float:
    return round(cost_usd(model, usage["input"], usage["output"]), 6)

"""Calling the service: one /chat or /search request, timed from the client's side.

Used by stage 9's check, stage 11's cache and reliability tests and stage 12's load test,
against any base URL (local, a notebook, or the cloud deployment).
"""

import json
import os
import time
from pathlib import Path

import numpy as np


def load_users(path) -> list[dict]:
    return json.loads(Path(path).read_text())


def proxy_headers() -> dict:
    """Modal's proxy auth token, when MODAL_PROXY_KEY and MODAL_PROXY_SECRET are set.

    The deployed API has requires_proxy_auth on, so Modal turns away requests without the token
    before a GPU container starts. Local and Kaggle servers ignore the headers.
    """
    key, secret = os.environ.get("MODAL_PROXY_KEY"), os.environ.get("MODAL_PROXY_SECRET")
    return {"Modal-Key": key, "Modal-Secret": secret} if key and secret else {}


def headers(user: dict) -> dict:
    return {"Authorization": f"Bearer {user['key']}"}


async def chat_once(client, base_url: str, user: dict, session_id: str, message: str, use_cache: bool = True) -> dict:
    """POST /chat and read the event stream to its end.

    Returns status, http_status, ttft_s (first answer token), total_s, the done event's
    fields (or the error), and the number of token events.
    """
    body = {"session_id": session_id, "user_id": user["user_id"], "message": message, "use_cache": use_cache}
    started = time.perf_counter()
    out = {"user_id": user["user_id"], "message": message, "status": "error", "http_status": None, "ttft_s": None,
           "tokens_streamed": 0, "error": None}
    try:
        async with client.stream("POST", f"{base_url}/chat", json=body, headers=headers(user)) as response:
            out["http_status"] = response.status_code
            if response.status_code != 200:
                out["error"] = f"HTTP {response.status_code}: {(await response.aread()).decode()[:200]}"
                return out
            event = None
            async for line in response.aiter_lines():
                if line.startswith("event: "):
                    event = line[7:].strip()
                elif line.startswith("data: "):
                    data = json.loads(line[6:])
                    if event == "token":
                        out["tokens_streamed"] += 1
                        if out["ttft_s"] is None:
                            out["ttft_s"] = time.perf_counter() - started
                    elif event == "meta":
                        out["meta"] = data
                    elif event == "done":
                        out.update(status="ok", done=data)
                    elif event == "error":
                        out["error"] = data["error"]
        if out["status"] != "ok" and out["error"] is None:
            out["error"] = "stream ended without a done event"
    except Exception as error:
        out["error"] = f"{type(error).__name__}: {error}"
    finally:
        out["total_s"] = time.perf_counter() - started
    return out


async def search_once(client, base_url: str, user: dict, query: str, use_cache: bool = True, k: int | None = None) -> dict:
    started = time.perf_counter()
    out = {"status": "error", "http_status": None, "error": None, "query": query}
    try:
        response = await client.post(f"{base_url}/search", headers=headers(user),
                                     json={"user_id": user["user_id"], "query": query, "use_cache": use_cache, **({"k": k} if k else {})})
        out["http_status"] = response.status_code
        if response.status_code == 200:
            out.update(status="ok", **response.json())
        else:
            out["error"] = f"HTTP {response.status_code}: {response.text[:200]}"
    except Exception as error:
        out["error"] = f"{type(error).__name__}: {error}"
    out["total_s"] = time.perf_counter() - started
    return out


def percentiles(values, qs=(50, 95, 99)) -> dict:
    values = [v for v in values if v is not None]
    if not values:
        return {f"p{q}": None for q in qs}
    return {f"p{q}": round(float(np.percentile(values, q)), 3) for q in qs}

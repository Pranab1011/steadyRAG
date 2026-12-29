"""Stage 9: one trace per request, to a JSONL file or to Postgres.

A trace records who asked, what was searched, how long each step took (rewrite, embed,
search, bm25, fuse, rerank, time to the first answer token, the whole request), which
passages were used, tokens, cost, cache hits, retries and any error.

Decisions:
- JSONL by default: one line per request, appended under a lock, flushed every time.
- With DATABASE_URL set (Supabase gives one), traces go to the request_traces table
  instead, created if missing. Columns for what is filtered on most (time, user, status,
  latency, cost), and the whole trace as JSONB.
- A JSONL line is appended as the response ends; a Postgres insert runs in a worker
  thread, so a slow database never delays an answer. A failed write is logged, not
  raised: losing a trace is better than failing the request it describes.
"""

import json
import logging
import threading
from pathlib import Path

log = logging.getLogger("steadyrag.traces")

CREATE_TABLE = """
create table if not exists request_traces (
    request_id text primary key,
    ts timestamptz not null,
    user_id text,
    endpoint text,
    status text,
    total_ms double precision,
    cost_usd double precision,
    trace jsonb not null
)"""

INSERT = """
insert into request_traces (request_id, ts, user_id, endpoint, status, total_ms, cost_usd, trace)
values (%s, %s, %s, %s, %s, %s, %s, %s) on conflict (request_id) do nothing"""


class JsonlTraces:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()

    def write(self, trace: dict) -> None:
        line = json.dumps(trace) + "\n"
        with self.lock, open(self.path, "a") as f:
            f.write(line)


class PostgresTraces:
    remote = True

    def __init__(self, url: str, connect=None):
        if connect is None:
            import psycopg

            connect = psycopg.connect
        self.connection = connect(url, autocommit=True)
        self.lock = threading.Lock()
        with self.lock:
            self.connection.execute(CREATE_TABLE)

    def write(self, trace: dict) -> None:
        row = (trace["request_id"], trace["ts"], trace.get("user_id"), trace.get("endpoint"), trace.get("status"),
               trace.get("timings_ms", {}).get("total"), trace.get("cost_usd"), json.dumps(trace))
        with self.lock:
            self.connection.execute(INSERT, row)


def open_sink(settings, base: Path):
    if settings.database_url:
        return PostgresTraces(settings.database_url)
    return JsonlTraces(settings.traces_file(base))


def safe_write(sink, trace: dict) -> None:
    try:
        sink.write(trace)
    except Exception:
        log.exception("could not write trace %s", trace.get("request_id"))


def read_jsonl(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]

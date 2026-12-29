"""Stage 11: retries with backoff, a rate limit per user, and injected faults for testing them.

Decisions:
- Retries use tenacity: exponential backoff with jitter (0.2 s, 0.4 s, ... capped at 2 s)
  so many clients that failed together do not retry together.
- Qdrant searches are retried on any error except a mistake in the request
  (ValueError, TypeError): those would fail again.
- Claude calls are retried on timeouts, lost connections, 408, 429 and 5xx. The SDK's own
  retries are turned off (max_retries=0) so there is one policy, and its count is traced.
  A stream is retried only before its first token: after that the user has seen text.
- The rate limit is a token bucket per user: up to `per_minute` requests at once, then one
  more every 60 / per_minute seconds. It lives in this process, so it holds for one
  server; several servers would need a shared store such as Redis.
- Faults: STEADYRAG_FAULTS="qdrant:0.3" makes 30% of Qdrant calls raise before they are
  sent, to check that retries hide them. Seeded, so a test run is repeatable.
"""

import random
import threading
import time

from tenacity import RetryCallState, Retrying, retry_if_exception, stop_after_attempt, wait_exponential_jitter

RETRY_STATUSES = {408, 409, 429}


class InjectedFault(ConnectionError):
    """A failure made on purpose by STEADYRAG_FAULTS."""


class Faults:
    def __init__(self, rates: dict[str, float], seed: int = 0):
        self.rates = rates
        self.random = random.Random(seed)
        self.lock = threading.Lock()

    def maybe_fail(self, name: str) -> None:
        rate = self.rates.get(name, 0.0)
        if rate:
            with self.lock:
                fail = self.random.random() < rate
            if fail:
                raise InjectedFault(f"injected {name} fault")


def wait_policy():
    return wait_exponential_jitter(initial=0.2, max=2.0, jitter=0.2)


def backoff_seconds(attempt: int) -> float:
    """The same schedule for the hand-written stream retry loop."""
    return min(2.0, 0.2 * 2**attempt) + random.uniform(0, 0.2)


def call_with_retries(fn, retries: int, counter: dict, name: str, retry_on=lambda e: not isinstance(e, (ValueError, TypeError))):
    """fn() with up to `retries` retries; counter[name] counts the retries made."""

    def count(state: RetryCallState):
        counter[name] = counter.get(name, 0) + 1

    for attempt in Retrying(stop=stop_after_attempt(retries + 1), wait=wait_policy(), retry=retry_if_exception(retry_on),
                            before_sleep=count, reraise=True):
        with attempt:
            return fn()


def is_retryable_llm_error(error: Exception) -> bool:
    if isinstance(error, (InjectedFault, TimeoutError, ConnectionError)):
        return True
    status = getattr(error, "status_code", None)
    if isinstance(status, int):
        return status in RETRY_STATUSES or status >= 500
    # anthropic.APIConnectionError and APITimeoutError carry no status
    return type(error).__name__ in {"APIConnectionError", "APITimeoutError"}


class RateLimiter:
    def __init__(self, per_minute: int, clock=time.monotonic):
        self.capacity = float(per_minute)
        self.refill_per_s = per_minute / 60.0
        self.clock = clock
        self.buckets: dict[str, tuple[float, float]] = {}  # user -> (tokens, last time)
        self.lock = threading.Lock()

    def allow(self, user: str) -> tuple[bool, float]:
        """(allowed, seconds to wait before the next request would be)."""
        now = self.clock()
        with self.lock:
            tokens, last = self.buckets.get(user, (self.capacity, now))
            tokens = min(self.capacity, tokens + (now - last) * self.refill_per_s)
            if tokens >= 1:
                self.buckets[user] = (tokens - 1, now)
                return True, 0.0
            self.buckets[user] = (tokens, now)
            return False, (1 - tokens) / self.refill_per_s

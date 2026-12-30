"""Step 3: Reliability primitives — rate limiting, timeouts, and retries with backoff + jitter.

Why this exists in an AI API Gateway:
1. Rate limiting protects your LLM quota and bill from buggy loops or abusive clients.
2. Timeouts prevent a hung upstream LLM call from tying up server workers forever.
3. Exponential backoff + jitter retries transient hiccups (429, 503, network timeout)
   without hammering an already-overloaded upstream ("thundering herd").
4. Non-retryable errors (400, 401, 403, 404) fail fast immediately.
"""

from __future__ import annotations

import math
import random
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable
from typing import TypeVar

from google.genai import errors as genai_errors

T = TypeVar("T")

RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


class SlidingWindowRateLimiter:
    """Thread-safe in-memory per-client sliding-window rate limiter.

    Production note:
      This works for a single server instance. When scaling to multiple Cloud Run
      instances, move this state to a shared store (e.g. Redis / Memorystore) or
      enforce rate limits at the edge (Cloud Armor / API Gateway).
    """

    def __init__(self, max_requests: int = 5, window_sec: float = 60.0) -> None:
        self.max_requests = max_requests
        self.window_sec = window_sec
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, client_key: str) -> tuple[bool, int, int]:
        """Check and record a request for `client_key`.

        Returns:
            (allowed, remaining_requests, retry_after_seconds)
        """
        now = time.monotonic()
        cutoff = now - self.window_sec

        with self._lock:
            timestamps = self._hits[client_key]
            # Drop timestamps older than the rolling window.
            while timestamps and timestamps[0] <= cutoff:
                timestamps.popleft()

            if len(timestamps) >= self.max_requests:
                oldest = timestamps[0]
                retry_after = max(1, math.ceil(self.window_sec - (now - oldest)))
                return False, 0, retry_after

            timestamps.append(now)
            remaining = self.max_requests - len(timestamps)
            return True, remaining, 0


def is_retryable_error(exc: Exception) -> bool:
    """Decide whether an upstream failure is transient (retry) or permanent (fail fast)."""
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True

    # Catch httpx timeouts / transient connection errors without hard-importing httpx.
    exc_name = type(exc).__name__
    if exc_name in {"TimeoutException", "ReadTimeout", "ConnectTimeout", "ConnectError", "RemoteProtocolError"}:
        return True

    if isinstance(exc, genai_errors.APIError):
        return exc.code in RETRYABLE_STATUS_CODES

    return False


def call_with_retry(
    fn: Callable[[], T],
    *,
    max_attempts: int = 3,
    base_delay_sec: float = 0.5,
    max_delay_sec: float = 4.0,
) -> tuple[T, int]:
    """Run `fn()` with capped exponential backoff + random jitter on transient errors.

    Example delays (before jitter):
      attempt 1 fails -> sleep ~0.5s
      attempt 2 fails -> sleep ~1.0s
      attempt 3 fails -> raise original error
    """
    last_exc: Exception | None = None

    for attempt in range(1, max_attempts + 1):
        try:
            return fn(), attempt
        except Exception as exc:
            last_exc = exc
            if attempt >= max_attempts or not is_retryable_error(exc):
                raise

            # Exponential backoff: 0.5s, 1.0s, 2.0s ... capped at max_delay_sec
            exp_delay = min(max_delay_sec, base_delay_sec * (2 ** (attempt - 1)))
            # Random jitter spreads retries out so 100 failed clients don't retry in lockstep.
            jitter = random.uniform(0.0, exp_delay * 0.5)
            time.sleep(exp_delay + jitter)

    assert last_exc is not None
    raise last_exc

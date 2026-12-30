"""Step 4: Observability, token/cost tracking, and bounded TTL response caching.

Why this exists in an AI API Gateway:
1. Structured JSON logs to stdout are automatically indexed by Cloud Logging (Cloud Run),
   letting you filter by request_id, latency_ms, ttft_ms, model, and cost.
2. Never log raw API keys or raw user prompts (PII/secret leak risk) — hash client IDs.
3. Request-level token + cost tracking catches runaway prompts before a surprise bill hits.
4. Caching deterministic (temperature=0.0) responses slashes both latency and token spend.
"""

from __future__ import annotations

import hashlib
import json
import sys
import threading
import time
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Any

# Illustrative USD per 1,000,000 tokens (input, output).
# Update from your provider's pricing page or override via env in production.
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
    "mock-no-key": (0.0, 0.0),
}
DEFAULT_PRICING_PER_1M = (0.15, 0.60)


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate request cost in USD from token counts."""
    in_rate, out_rate = MODEL_PRICING_PER_1M.get(model, DEFAULT_PRICING_PER_1M)
    cost = (input_tokens * in_rate + output_tokens * out_rate) / 1_000_000
    return round(cost, 8)


def extract_usage(response: Any) -> tuple[int, int, int]:
    """Safely read (input_tokens, output_tokens, total_tokens) from a Gemini response/chunk."""
    meta = getattr(response, "usage_metadata", None)
    if meta is None:
        return 0, 0, 0
    in_tok = int(getattr(meta, "prompt_token_count", None) or 0)
    out_tok = int(getattr(meta, "candidates_token_count", None) or 0)
    total_tok = int(getattr(meta, "total_token_count", None) or (in_tok + out_tok))
    return in_tok, out_tok, total_tok


def hash_client_key(raw_key: str) -> str:
    """One-way short hash so logs can group by caller without ever storing raw API keys."""
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:12]


def make_cache_key(model: str, text: str) -> str:
    """Deterministic cache key scoped by model name + exact input text."""
    normalized = f"{model}|{text.strip()}"
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


class BoundedTTLCache:
    """Thread-safe in-memory LRU + TTL cache.

    Production note:
      Just like rate limiting, an in-memory cache is per-instance.
      For multi-instance Cloud Run fleets, back this with Redis/Memorystore,
      and consider semantic caching (embedding similarity) for near-duplicate queries.
    """

    def __init__(self, max_entries: int = 256, ttl_sec: float = 300.0) -> None:
        self.max_entries = max_entries
        self.ttl_sec = ttl_sec
        self._store: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> Any | None:
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            expires_at, value = entry
            if now >= expires_at:
                del self._store[key]
                return None
            self._store.move_to_end(key)
            return value

    def set(self, key: str, value: Any) -> None:
        expires_at = time.monotonic() + self.ttl_sec
        with self._lock:
            self._store[key] = (expires_at, value)
            self._store.move_to_end(key)
            while len(self._store) > self.max_entries:
                self._store.popitem(last=False)


class MetricsStore:
    """Thread-safe in-process counters exposed at GET /v1/metrics."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.total_requests = 0
        self.cache_hits = 0
        self.error_count = 0
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_estimated_cost_usd = 0.0

    def record(
        self,
        *,
        cache_hit: bool = False,
        is_error: bool = False,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cost_usd: float = 0.0,
    ) -> None:
        with self._lock:
            self.total_requests += 1
            if cache_hit:
                self.cache_hits += 1
            if is_error:
                self.error_count += 1
            self.total_input_tokens += input_tokens
            self.total_output_tokens += output_tokens
            self.total_estimated_cost_usd = round(self.total_estimated_cost_usd + cost_usd, 8)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            hit_rate = (
                round(self.cache_hits / self.total_requests, 4)
                if self.total_requests > 0
                else 0.0
            )
            return {
                "total_requests": self.total_requests,
                "cache_hits": self.cache_hits,
                "cache_hit_rate": hit_rate,
                "error_count": self.error_count,
                "total_input_tokens": self.total_input_tokens,
                "total_output_tokens": self.total_output_tokens,
                "total_estimated_cost_usd": self.total_estimated_cost_usd,
            }


def log_llm_event(
    *,
    request_id: str,
    endpoint: str,
    client_key: str,
    model: str,
    status: str,
    latency_ms: float,
    attempts: int = 1,
    cache_hit: bool = False,
    ttft_ms: float | None = None,
    input_tokens: int = 0,
    output_tokens: int = 0,
    estimated_cost_usd: float = 0.0,
    error: str | None = None,
) -> None:
    """Emit a single-line structured JSON log to stdout (Cloud Logging friendly)."""
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": "llm_request",
        "request_id": request_id,
        "endpoint": endpoint,
        "client_key_hash": hash_client_key(client_key),
        "model": model,
        "status": status,
        "cache_hit": cache_hit,
        "attempts": attempts,
        "ttft_ms": ttft_ms,
        "latency_ms": round(latency_ms, 1),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "estimated_cost_usd": estimated_cost_usd,
        "error": error,
    }
    print(json.dumps(record), file=sys.stdout, flush=True)

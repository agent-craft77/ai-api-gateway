"""Step 4 deterministic tests for cost estimation, TTL caching, hashing, and metrics.

Run with:
  .venv/bin/python tests/test_observability.py
"""

from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.observability import (
    BoundedTTLCache,
    MetricsStore,
    estimate_cost_usd,
    hash_client_key,
    make_cache_key,
)


class TestObservability(unittest.TestCase):
    def test_estimate_cost_usd(self) -> None:
        # gemini-3.5-flash-lite: $0.10 / 1M input, $0.40 / 1M output
        cost = estimate_cost_usd("gemini-3.5-flash-lite", input_tokens=1_000_000, output_tokens=500_000)
        self.assertAlmostEqual(cost, 0.30, places=6)
        self.assertEqual(estimate_cost_usd("mock-no-key", 1000, 1000), 0.0)

    def test_ttl_cache_hit_and_expiry(self) -> None:
        cache = BoundedTTLCache(max_entries=2, ttl_sec=0.05)
        k1 = make_cache_key("gemini-3.5-flash-lite", "hello")
        self.assertIsNone(cache.get(k1))

        cache.set(k1, {"sentiment": "positive"})
        self.assertEqual(cache.get(k1), {"sentiment": "positive"})

        time.sleep(0.06)
        self.assertIsNone(cache.get(k1))

    def test_ttl_cache_evicts_oldest_when_full(self) -> None:
        cache = BoundedTTLCache(max_entries=2, ttl_sec=60.0)
        cache.set("k1", "v1")
        cache.set("k2", "v2")
        cache.set("k3", "v3")
        self.assertIsNone(cache.get("k1"))
        self.assertEqual(cache.get("k2"), "v2")
        self.assertEqual(cache.get("k3"), "v3")

    def test_client_key_hash_does_not_leak_secret(self) -> None:
        secret = "sk-super-secret-api-key-12345"
        hashed = hash_client_key(secret)
        self.assertEqual(len(hashed), 12)
        self.assertNotIn("secret", hashed)
        self.assertEqual(hashed, hash_client_key(secret))

    def test_metrics_store_accumulates(self) -> None:
        m = MetricsStore()
        m.record(cache_hit=False, input_tokens=100, output_tokens=50, cost_usd=0.00003)
        m.record(cache_hit=True, input_tokens=0, output_tokens=0, cost_usd=0.0)
        snap = m.snapshot()
        self.assertEqual(snap["total_requests"], 2)
        self.assertEqual(snap["cache_hits"], 1)
        self.assertEqual(snap["cache_hit_rate"], 0.5)
        self.assertEqual(snap["total_input_tokens"], 100)
        self.assertEqual(snap["total_output_tokens"], 50)


if __name__ == "__main__":
    unittest.main(verbosity=2)

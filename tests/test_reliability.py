"""Step 3 deterministic tests for retries, fail-fast, and rate limiting.

Run with:
  .venv/bin/python tests/test_reliability.py
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

from google.genai import errors as genai_errors

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.reliability import SlidingWindowRateLimiter, call_with_retry


class TestReliability(unittest.TestCase):
    def test_retries_transient_503_then_succeeds(self) -> None:
        calls = 0

        def flaky_call() -> str:
            nonlocal calls
            calls += 1
            if calls < 3:
                raise genai_errors.ServerError(503, {"error": {"message": "overloaded"}})
            return "ok"

        result, attempts = call_with_retry(flaky_call, max_attempts=3, base_delay_sec=0.01)
        self.assertEqual(result, "ok")
        self.assertEqual(attempts, 3)

    def test_fails_fast_on_permanent_404(self) -> None:
        calls = 0

        def bad_model_call() -> str:
            nonlocal calls
            calls += 1
            raise genai_errors.ClientError(404, {"error": {"message": "model not found"}})

        with self.assertRaises(genai_errors.ClientError):
            call_with_retry(bad_model_call, max_attempts=3, base_delay_sec=0.01)

        # Must NOT retry a permanent 404!
        self.assertEqual(calls, 1)

    def test_sliding_window_rate_limiter_blocks_after_limit(self) -> None:
        limiter = SlidingWindowRateLimiter(max_requests=2, window_sec=60.0)

        allowed1, rem1, _ = limiter.check("user-a")
        allowed2, rem2, _ = limiter.check("user-a")
        allowed3, rem3, retry_after = limiter.check("user-a")
        other_allowed, other_rem, _ = limiter.check("user-b")

        self.assertEqual((allowed1, rem1), (True, 1))
        self.assertEqual((allowed2, rem2), (True, 0))
        self.assertFalse(allowed3)
        self.assertEqual(rem3, 0)
        self.assertGreaterEqual(retry_after, 1)
        # Different client key has its own independent quota.
        self.assertEqual((other_allowed, other_rem), (True, 1))


if __name__ == "__main__":
    unittest.main(verbosity=2)

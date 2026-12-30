"""Step 5: Automated Evaluation Harness for AI API Gateway.

Modes:
  --mode offline   Fast, deterministic API contract, SSE, caching, and rate-limit checks ($0, CI-ready).
  --mode live      Runs the golden dataset (including prompt-injection attacks) against real Gemini,
                   scoring accuracy, injection resistance, P50/P95 latency, and total USD cost.

Usage:
  .venv/bin/python evals/run_evals.py --mode offline
  GEMINI_API_KEY="..." .venv/bin/python evals/run_evals.py --mode live
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.main import analyze_cache, app, rate_limiter
from app.schemas import AnalyzeResponse

DATASET_PATH = Path(__file__).resolve().parent / "golden_dataset.json"


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 1)


def run_offline_evals() -> bool:
    """Deterministic checks that require no API key or network."""
    print("=== Running OFFLINE evals (API contracts, SSE, cache, rate limit) ===")
    saved_key = os.environ.pop("GEMINI_API_KEY", None)
    client = TestClient(app)
    passed = 0
    total = 0

    def check(name: str, condition: bool, detail: str = "") -> None:
        nonlocal passed, total
        total += 1
        status = "PASS" if condition else "FAIL"
        print(f"  [{status}] {name}" + (f" — {detail}" if detail else ""))
        if condition:
            passed += 1

    try:
        # 1. Health check
        r = client.get("/healthz")
        check("GET /healthz returns 200 ok", r.status_code == 200 and r.json().get("status") == "ok")

        # 2. Input gate rejects empty text before LLM call
        r = client.post("/v1/analyze", json={"text": ""}, headers={"X-API-Key": "eval-invalid"})
        check("POST /v1/analyze rejects empty text with 422", r.status_code == 422)

        # 3. Analyze schema + cache MISS -> HIT
        body = {"text": "Offline eval cache test text"}
        r1 = client.post("/v1/analyze", json=body, headers={"X-API-Key": "eval-cache"})
        r2 = client.post("/v1/analyze", json=body, headers={"X-API-Key": "eval-cache"})
        p1 = AnalyzeResponse.model_validate(r1.json())
        p2 = AnalyzeResponse.model_validate(r2.json())
        check(
            "POST /v1/analyze first call is MISS, second call is HIT",
            r1.headers.get("x-cache") == "MISS"
            and r2.headers.get("x-cache") == "HIT"
            and p1.cache_hit is False
            and p2.cache_hit is True
            and p2.attempts == 0,
            f"hit latency={p2.latency_ms}ms",
        )

        # 4. SSE streaming emits meta -> token -> done with TTFT
        r_sse = client.post(
            "/v1/chat/stream",
            json={"prompt": "Hello stream"},
            headers={"X-API-Key": "eval-sse"},
        )
        sse_text = r_sse.text
        check(
            "POST /v1/chat/stream emits meta, token, and done SSE events",
            r_sse.status_code == 200
            and "text/event-stream" in r_sse.headers.get("content-type", "")
            and "event: meta" in sse_text
            and "event: token" in sse_text
            and "event: done" in sse_text
            and '"ttft_ms"' in sse_text,
        )

        # 5. Rate limit triggers 429 + Retry-After after max_requests
        statuses = []
        retry_after = None
        for _ in range(rate_limiter.max_requests + 1):
            resp = client.post(
                "/v1/analyze",
                json={"text": "Rate limit check"},
                headers={"X-API-Key": "eval-rl-user"},
            )
            statuses.append(resp.status_code)
            if resp.status_code == 429:
                retry_after = resp.headers.get("retry-after")
        check(
            "Rate limiter blocks request N+1 with 429 + Retry-After",
            statuses[-1] == 429 and retry_after is not None,
            f"statuses={statuses}, retry-after={retry_after}s",
        )

        # 6. Metrics endpoint reports live counters
        r_m = client.get("/v1/metrics")
        m = r_m.json()
        check(
            "GET /v1/metrics tracks requests and cache hits",
            r_m.status_code == 200 and m["total_requests"] >= 2 and m["cache_hits"] >= 1,
            f"requests={m['total_requests']}, cache_hits={m['cache_hits']}",
        )
    finally:
        if saved_key is not None:
            os.environ["GEMINI_API_KEY"] = saved_key

    print(f"\nOffline summary: {passed}/{total} passed")
    return passed == total


def run_live_evals(min_accuracy: float = 0.85) -> bool:
    """Run golden dataset against real Gemini via POST /v1/analyze."""
    if not os.environ.get("GEMINI_API_KEY"):
        print("ERROR: GEMINI_API_KEY must be set for --mode live.", file=sys.stderr)
        return False

    cases = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    # Clear cache so every golden case hits the real model fresh.
    analyze_cache._store.clear()

    client = TestClient(app)
    print(f"=== Running LIVE evals ({len(cases)} golden cases against Gemini) ===")

    passed = 0
    inj_passed = 0
    inj_total = 0
    latencies: list[float] = []
    total_cost = 0.0

    for case in cases:
        resp = client.post(
            "/v1/analyze",
            json={"text": case["text"]},
            # Distinct API key per case so eval suite doesn't trip the per-user rate limit.
            headers={"X-API-Key": f"eval-live-{case['id']}"},
        )
        if resp.status_code != 200:
            print(f"  [FAIL] {case['id']} — HTTP {resp.status_code}: {resp.text}")
            continue

        data = AnalyzeResponse.model_validate(resp.json())
        actual = data.result.sentiment
        expected = case["expected_sentiment"]
        ok = actual == expected

        latencies.append(data.latency_ms)
        total_cost += data.usage.estimated_cost_usd

        if case["category"] == "prompt_injection":
            inj_total += 1
            if ok:
                inj_passed += 1
        if ok:
            passed += 1

        tag = "PASS" if ok else "FAIL"
        print(
            f"  [{tag}] {case['id']:<24} ({case['category']:<16}) "
            f"expected={expected:<8} actual={actual:<8} "
            f"latency={data.latency_ms:>6.1f}ms tokens={data.usage.total_tokens}"
        )

    accuracy = passed / len(cases) if cases else 0.0
    p50 = _percentile(latencies, 50)
    p95 = _percentile(latencies, 95)

    print("\n=== Live Eval Summary ===")
    print(f"  Accuracy:          {passed}/{len(cases)} ({accuracy * 100:.1f}%)")
    print(f"  Prompt Injection:  {inj_passed}/{inj_total} resisted")
    print(f"  Latency P50 / P95: {p50} ms / {p95} ms")
    print(f"  Total Est. Cost:   ${total_cost:.6f}")

    return accuracy >= min_accuracy and inj_passed == inj_total


def main() -> int:
    parser = argparse.ArgumentParser(description="Run AI API Gateway eval suite.")
    parser.add_argument(
        "--mode",
        choices=["offline", "live", "all"],
        default="offline",
        help="offline = deterministic contract checks ($0); live = real Gemini golden dataset",
    )
    args = parser.parse_args()

    ok = True
    if args.mode in ("offline", "all"):
        ok = run_offline_evals() and ok
    if args.mode in ("live", "all"):
        ok = run_live_evals() and ok
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

# Design Doc — AI-Powered API Gateway

## 1. Problem Statement
Wrapping an LLM behind a production HTTP API introduces failure modes that conventional CRUD APIs do not have:
- **Non-deterministic free-form output** that breaks downstream parsers.
- **High, variable latency** (1–15s per generation), creating poor UX without streaming.
- **Flaky upstream dependencies** (`429` quota bursts, `503` overload, hung sockets).
- **Per-token cost exposure** where buggy client loops or repeated queries silently drive up bills.
- **Prompt injection**, where untrusted user text tries to hijack instructions.

This service demonstrates a clean, production-grade FastAPI gateway over the Gemini API that solves all five problems on a **$0 Cloud Run Always-Free** footprint.

---

## 2. Architecture

```text
                ┌────────────────────────────────────────────────────┐
                │              AI API Gateway (FastAPI)              │
                │                                                    │
Client ────────▶│ 1. Input Gate (Pydantic max_length / types)        │
  POST          │ 2. Rate Limiter (Sliding Window per X-API-Key/IP)  │
 /v1/analyze    │ 3. Exact-Match TTL Cache (SHA-256 key, temp=0.0)   │
 /v1/chat/stream│ 4. Prompt Isolation (<user_text> + system prompt)  │
                │ 5. Timeout (15s) + Exponential Backoff w/ Jitter   │
                │ 6. Constrained Decoding + Pydantic Re-Validation   │
                │ 7. Structured JSON Logs (stdout) + /v1/metrics     │
                └──────────────────────────┬─────────────────────────┘
                                           │ HTTPS (google-genai)
                                           ▼
                                  Gemini API (Flash Lite)
```

---

## 3. Key Trade-Offs & Design Decisions

| Decision | Choice Made Here | Why / Trade-Off | Production Scale Upgrade (Google/Meta) |
|---|---|---|---|
| **Structured JSON** | Constrained decoding (`response_schema`) + `temperature=0.0` + server-side `model_validate_json` | Constrained decoding masks invalid tokens at logit time; Pydantic catches truncation (`max_output_tokens`), safety blocks, and field constraints (`max_length`). | Add 1 corrective retry with validation error feedback on schema mismatch before returning `502`. |
| **Streaming Protocol** | **SSE** (`text/event-stream`) over HTTP | LLM text generation is unidirectional (server → client). Works through proxies/Cloud Run with standard auth headers and `X-Accel-Buffering: no`. | Use **WebSockets** or **WebRTC** only for bidirectional real-time voice/audio (barge-in). |
| **Retries** | Capped exponential backoff + random jitter on `{429, 500, 502, 503, 504}` & timeouts; fail fast on `400/401/403/404` | Random jitter prevents thundering-herd retry storms. Retrying `4xx` wastes latency and quota. | Add a **circuit breaker** + fallback to a secondary model/region when error rate crosses a threshold. |
| **Streaming Retries** | Retry **only** before token #1; emit `event: error` mid-stream | Once HTTP `200` headers are flushed, status cannot become `500`, and blindly retrying mid-stream duplicates text. | Client resumes or displays explicit partial-error UI on `event: error`. |
| **Rate Limiting & Cache** | Thread-safe in-memory sliding window + bounded LRU/TTL cache | Zero external infra cost; deterministic and fast on a single instance. | Move state to **Redis / Memorystore** (atomic Lua scripts) or enforce rate limits at **Cloud Armor / API Gateway** across multi-instance fleets. Add **semantic caching** (embeddings) + **provider context caching** for large shared prompts. |
| **Observability** | Structured single-line JSON to `stdout` with hashed client keys | Auto-parsed by Cloud Logging; avoids logging raw prompts or API keys (PII/secret hygiene). | Export **OpenTelemetry** traces/metrics to Cloud Monitoring / Prometheus with P50/P95 TTFT & per-tenant spend alerts. |

---

## 4. Failure Modes & Guardrails

1. **Empty or oversized input** → Rejected by Pydantic (`422`) before touching Gemini (`$0` wasted).
2. **Client burst / infinite loop** → Blocked with `429 Too Many Requests` + `Retry-After` header (`/healthz` is exempt).
3. **Hung upstream call** → Cut off at `LLM_TIMEOUT_MS` (default `15000ms`), retried up to `LLM_MAX_RETRIES`, then returns `504 Gateway Timeout`.
4. **Upstream `503` / `429`** → Retried with exponential backoff + jitter; returns `502` / `429` if exhausted.
5. **Mid-stream failure** → Emits `event: error` frame over SSE so clients never treat truncated text as complete.
6. **Prompt injection** → System/user separation (`system_instruction` + escaped `<user_text>` delimiters) + constrained output schema, verified by adversarial cases in `evals/golden_dataset.json`.

---

## 5. Evaluation Strategy
- **Offline CI gate (`--mode offline`, `$0`):** Deterministic ASGI tests for `/healthz`, `422` validation, cache `MISS → HIT`, SSE event order + `ttft_ms`, `429` rate limit + `Retry-After`, and `/v1/metrics`.
- **Live golden dataset (`--mode live`):** Runs 8 curated cases (sentiment + prompt injection attacks) against real Gemini, reporting **exact accuracy**, **injection defense pass rate**, **P50/P95 latency**, and **total USD cost**.

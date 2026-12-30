# AI API Gateway

A production-oriented **AI-Powered API Backend** built with FastAPI and the Gemini API (`google-genai`), demonstrating structured outputs, Server-Sent Events (SSE) streaming with TTFT tracking, timeouts, retries with exponential backoff + jitter, rate limiting, response caching, structured cost logging, prompt-injection defense, and an automated eval harness.

See **[DESIGN.md](DESIGN.md)** for architecture diagrams, trade-offs, failure modes, and Google/Meta-scale production upgrades.

## Endpoints

| Method & Path | Purpose |
|---|---|
| `GET /healthz` | Cheap liveness check (never calls the LLM, never rate-limited) |
| `GET /v1/metrics` | Live cumulative requests, cache hit rate, errors, tokens, and estimated USD cost |
| `POST /v1/analyze` | Strict JSON output (`response_schema` + `temperature=0.0` + Pydantic validation) with TTL caching, prompt-injection isolation, retries, and cost tracking |
| `POST /v1/chat/stream` | Token-by-token **SSE** streaming (`meta` → `token` → `done` / `error`) reporting `ttft_ms`, `total_ms`, and token usage |

## Quick Start (Local)

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Optional: set your free Google AI Studio key (omit to run in local mock mode)
export GEMINI_API_KEY="your-key-here"

.venv/bin/uvicorn app.main:app --reload --port 8001
```

Test structured output (run twice to see `X-Cache: MISS` → `X-Cache: HIT`):
```bash
curl -i -X POST http://localhost:8001/v1/analyze \
  -H "Content-Type: application/json" \
  -d '{"text": "The new checkout flow is super fast and intuitive!"}'
```

Test SSE streaming live (`-N` disables curl buffering):
```bash
curl -N -X POST http://localhost:8001/v1/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Explain Server-Sent Events in 3 short sentences."}'
```

## Tests & Evaluations

```bash
# Deterministic unit tests (retries, fail-fast, rate limit, cache, cost, hashing)
.venv/bin/python tests/test_reliability.py
.venv/bin/python tests/test_observability.py

# Offline CI evals ($0, no API key required)
.venv/bin/python evals/run_evals.py --mode offline

# Live golden-dataset + prompt-injection evals against Gemini
GEMINI_API_KEY="your-key-here" .venv/bin/python evals/run_evals.py --mode live
```

## Deploy to Cloud Run ($0 Free Tier, Scale-to-Zero)

```bash
gcloud run deploy ai-api-gateway \
  --source . \
  --region us-central1 \
  --set-env-vars GEMINI_MODEL=gemini-3.5-flash-lite,RATE_LIMIT_REQUESTS=10,RATE_LIMIT_WINDOW_SEC=60 \
  --set-secrets GEMINI_API_KEY=gemini-api-key:latest \
  --no-allow-unauthenticated
```
*(Or pass `GEMINI_API_KEY` via `--set-env-vars` for a quick test, then proxy locally with `gcloud run services proxy ai-api-gateway --region us-central1 --port 8080`.)*

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `GEMINI_API_KEY` | *(unset → mock mode)* | Google AI Studio API key |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini model ID |
| `LLM_TIMEOUT_MS` | `15000` | Per-request upstream HTTP timeout (ms) |
| `LLM_MAX_RETRIES` | `3` | Max attempts for transient upstream errors |
| `RATE_LIMIT_REQUESTS` | `5` | Max requests per client per window |
| `RATE_LIMIT_WINDOW_SEC` | `60` | Sliding-window duration (seconds) |
| `CACHE_TTL_SEC` | `300` | TTL for exact-match `/v1/analyze` cache (seconds) |
